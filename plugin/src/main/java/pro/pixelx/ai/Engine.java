package pro.pixelx.ai;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Consumer;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The whole public face of the plugin; PixelX calls it by reflection, so keep the signatures:
 * {@code new Engine(InputStream)},
 * {@code complete(facts, prefix, maxTokens, minProbability, partial)}, {@code cancel()}.
 */
public final class Engine {
    private static final Pattern HEAL = Pattern.compile("(?:[A-Z]?[a-z]+|[A-Z]+| +)$");
    private static final Pattern ID = Pattern.compile("\\bid=(\\w+)");
    private static final Pattern LAYOUT = Pattern.compile("(?m)^// layout (\\w+):");

    private static final Pattern COMMENTS = Pattern.compile(
            "(\"(?:[^\"\\\\\n]++|\\\\.)*+\"|'(?:[^'\\\\\n]++|\\\\.)*+')|//[^\n]*+|/\\*.*?\\*/", Pattern.DOTALL);

    private static final int MAX_LINES = 12;
    /** How sure (geometric mean) a further line must be: inside an open block, and outside one. */
    private static final double INSIDE = 0.45, BEYOND = 0.75;

    private final Model model;
    private final int[] fed;
    private final float[][] states;
    private int cached;
    private volatile boolean cancelled;

    public Engine(InputStream modelFile) throws IOException {
        model = new Model(modelFile);
        fed = new int[model.ctx];
        states = new float[model.ctx][];
    }

    /** Stops the running {@link #complete}, which then returns what it has. */
    public void cancel() {
        cancelled = true;
    }

    /**
     * @param facts   "// layout name: Type id=x, ...\n" lines for the layouts the file uses, or ""
     * @param prefix  the file up to the cursor
     * @param partial if not null, gets the suggestion each time another line of it is ready
     * @return the rest of the cursor line, and as many further lines as the model is sure of and
     *         belong to the same piece of code; may be empty
     */
    public synchronized String complete(String facts, String prefix, int maxTokens, float minProbability,
                                        Consumer<String> partial) {
        cancelled = false;
        Tokenizer tok = model.tokenizer;
        maxTokens = Math.max(1, Math.min(maxTokens, model.ctx * 3 / 8));
        prefix = asTrained(Tokenizer.clean(prefix));
        if (prefix.length() > 6000) prefix = prefix.substring(prefix.length() - 6000);
        facts = Tokenizer.clean(facts);
        // The last word may be unfinished: take it back and make the model write it again.
        Matcher m = HEAL.matcher(prefix);
        String heal = m.find() ? m.group() : "";
        List<Integer> head = tok.encode(facts);
        if (head.size() > model.ctx / 2) head = head.subList(0, model.ctx / 2);
        List<Integer> body = tok.encode(prefix.substring(0, prefix.length() - heal.length()));
        int room = model.ctx - Math.min(maxTokens, 48) - head.size() - 1;
        if (body.size() > room) {
            // Cut at a line start that moves in big steps, so the cache survives typing.
            int start = (body.size() - room + 47) / 48 * 48;
            while (start < body.size() && body.get(start - 1) != Tokenizer.NEWLINE) start++;
            if (start >= body.size()) start = body.size() - room;
            body = body.subList(start, body.size());
        }
        int[] ids = new int[1 + head.size() + body.size()];
        int n = 0;
        ids[n++] = Tokenizer.BOS;
        for (int id : head) ids[n++] = id;
        for (int id : body) ids[n++] = id;

        int same = 0;
        while (same < cached && same < n && fed[same] == ids[same]) same++;
        cached = same;
        for (int p = same; p < n; p++) {
            if (cancelled) return "";
            feed(ids[p], p);
        }

        String typed = prefix.substring(Math.max(0, prefix.length() - 200));
        String start = prefix.substring(prefix.lastIndexOf('\n') + 1);      // what is on the cursor line
        int indent = indentation(start.trim().isEmpty() ? start + heal : start);
        StringBuilder done = new StringBuilder();       // accepted lines
        StringBuilder line = new StringBuilder();       // the line being written
        double logs = 0;
        int tokens = 0, lines = 0;
        boolean stopped = false;
        for (int step = 0; step < maxTokens && n < model.ctx && !cancelled; step++) {
            float[] logits = model.logits(states[n - 1]);
            boolean[] allowed = allowed(facts, typed + done + line, heal);
            float top = -Float.MAX_VALUE;
            int best = -1;
            for (int i = 0; i < logits.length; i++) {
                if ((allowed == null || allowed[i]) && logits[i] > top) {
                    top = logits[i];
                    best = i;
                }
            }
            if (best <= Tokenizer.BOS) break;
            double sum = 0;
            for (int i = 0; i < logits.length; i++) {
                if (allowed == null || allowed[i]) sum += Math.exp(logits[i] - top);
            }
            if (1 / sum < minProbability) {
                stopped = true;
                break;
            }
            logs -= Math.log(sum);
            tokens++;
            if (best == Tokenizer.NEWLINE) {
                if (!heal.isEmpty()) break;
                double sure = Math.exp(logs / tokens);
                if (lines > 0) {
                    String text = line.toString();
                    int depth = depth(start + done);
                    int after = depth(start + done + "\n" + text);
                    // Right after "{" the first body line is the suggestion, not an extra.
                    double need = done.toString().trim().isEmpty() ? 0.3 : depth > 0 ? INSIDE : BEYOND;
                    if (text.trim().isEmpty() || indentation(text) < indent || after < 0 || sure < need
                            || repeats(done, text)) {
                        line.setLength(0);
                        break;
                    }
                    done.append('\n').append(text);
                } else {
                    // On an empty line there is nothing to anchor the guess, so ask for more.
                    if (start.trim().isEmpty() && sure < 0.6) return "";
                    done.append(line);
                }
                line.setLength(0);
                lines++;
                if (partial != null && !cancelled && done.length() > 0) partial.accept(done.toString());
                if (lines >= MAX_LINES || closed(start + done, lines)) break;
                logs = 0;
                tokens = 0;
                feed(best, n++);
                continue;
            }
            String text = tok.text[best];
            if (!heal.isEmpty()) {
                int used = Math.min(heal.length(), text.length());
                heal = heal.substring(used);
                text = text.substring(used);
            }
            line.append(text);
            feed(best, n++);
        }
        // The cursor line may end where the model got unsure; a further line only counts whole.
        if (lines == 0) {
            if (start.trim().isEmpty() && (tokens == 0 || Math.exp(logs / tokens) < 0.6)) return "";
            return line.toString();
        }
        return done.toString();
    }

    /** A small model can fall into writing the same statement again and again. */
    private static boolean repeats(CharSequence done, String next) {
        String line = next.trim();
        if (line.length() < 4 || line.equals("});")) return false;
        for (String before : done.toString().split("\n")) if (before.trim().equals(line)) return true;
        return false;
    }

    /** The statement or block the suggestion belongs to has ended. */
    private static boolean closed(String code, int lines) {
        String end = code.trim();
        return lines > 1 && depth(code) == 0 && (end.endsWith("}") || end.endsWith("});"));
    }

    /** Brackets opened minus brackets closed, ignoring those in strings and characters. */
    static int depth(String code) {
        int depth = 0;
        char quote = 0;
        for (int i = 0; i < code.length(); i++) {
            char c = code.charAt(i);
            if (quote != 0) {
                if (c == '\\') i++;
                else if (c == quote || c == '\n') quote = 0;
            } else if (c == '"' || c == '\'') {
                quote = c;
            } else if (c == '{' || c == '(') {
                depth++;
            } else if (c == '}' || c == ')') {
                depth--;
            }
        }
        return depth;
    }

    private static int indentation(String line) {
        int n = 0;
        while (n < line.length() && line.charAt(n) == ' ') n++;
        return n;
    }

    /** The training data has no comments, package lines or runs of blank lines (pxai/prepare.py). */
    static String asTrained(String code) {
        Matcher m = COMMENTS.matcher(code);
        StringBuffer plain = new StringBuffer();
        while (m.find()) {
            m.appendReplacement(plain, m.group(1) == null ? "" : Matcher.quoteReplacement(m.group(1)));
        }
        m.appendTail(plain);
        String[] lines = plain.toString().split("\n", -1);
        StringBuilder out = new StringBuilder();
        boolean blank = true;
        for (int i = 0; i < lines.length - 1; i++) {
            String line = lines[i].replaceAll("\\s+$", "");
            if (line.startsWith("package ") || line.isEmpty() && blank) continue;
            blank = line.isEmpty();
            out.append(line).append('\n');
        }
        return out.append(lines[lines.length - 1]).toString();
    }

    private void feed(int token, int pos) {
        states[pos] = model.step(token, pos);
        fed[pos] = token;
        cached = pos + 1;
    }

    /** Which tokens may come next, or null for any. */
    private boolean[] allowed(String facts, String code, String heal) {
        String[] text = model.tokenizer.text;
        if (!heal.isEmpty()) {
            boolean[] ok = new boolean[text.length];
            for (int i = 0; i < text.length; i++) {
                ok[i] = !text[i].isEmpty() && (text[i].startsWith(heal) || heal.startsWith(text[i]));
            }
            return ok;
        }
        // After "R.id." or "R.layout.", only names that exist.
        int at = code.length();
        while (at > 0 && (Character.isLetterOrDigit(code.charAt(at - 1)) || code.charAt(at - 1) == '_')) at--;
        String before = code.substring(0, at), word = code.substring(at);
        Pattern source = before.endsWith("R.id.") ? ID : before.endsWith("R.layout.") ? LAYOUT : null;
        if (source == null) return null;
        Set<String> names = new LinkedHashSet<>();
        for (Matcher m = source.matcher(facts); m.find(); ) names.add(m.group(1));
        if (names.isEmpty()) return null;
        boolean whole = names.contains(word);
        List<String> rest = new ArrayList<>();
        for (String name : names) {
            if (name.startsWith(word) && name.length() > word.length()) rest.add(name.substring(word.length()));
        }
        boolean[] ok = new boolean[text.length];
        Arrays.fill(ok, false);
        for (int i = 1; i < text.length; i++) {
            char first = text[i].isEmpty() ? 0 : text[i].charAt(0);
            boolean ends = first != '_' && !Character.isLetterOrDigit(first);
            if (whole && ends) ok[i] = true;
            for (String r : rest) if (!text[i].isEmpty() && r.startsWith(text[i])) ok[i] = true;
        }
        return ok;
    }
}
