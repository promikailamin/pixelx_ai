package pro.pixelx.ai;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The whole public face of the plugin; PixelX calls it by reflection, so keep the signatures:
 * {@code new Engine(InputStream)}, {@code complete(facts, prefix, maxTokens, minProbability)},
 * {@code cancel()}.
 */
public final class Engine {
    private static final Pattern HEAL = Pattern.compile("(?:[A-Z]?[a-z]+|[A-Z]+| +)$");
    private static final Pattern ID = Pattern.compile("\\bid=(\\w+)");
    private static final Pattern LAYOUT = Pattern.compile("(?m)^// layout (\\w+):");

    private static final Pattern COMMENTS = Pattern.compile(
            "(\"(?:[^\"\\\\\n]++|\\\\.)*+\"|'(?:[^'\\\\\n]++|\\\\.)*+')|//[^\n]*+|/\\*.*?\\*/", Pattern.DOTALL);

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
     * @param facts  "// layout name: Type id=x, ...\n" lines for the layouts the file uses, or ""
     * @param prefix the file up to the cursor
     * @return the rest of the cursor line, as far as the model is sure enough; may be empty
     */
    public synchronized String complete(String facts, String prefix, int maxTokens, float minProbability) {
        cancelled = false;
        Tokenizer tok = model.tokenizer;
        maxTokens = Math.max(1, Math.min(maxTokens, model.ctx / 4));
        prefix = asTrained(Tokenizer.clean(prefix));
        if (prefix.length() > 6000) prefix = prefix.substring(prefix.length() - 6000);
        facts = Tokenizer.clean(facts);
        // The last word may be unfinished: take it back and make the model write it again.
        Matcher m = HEAL.matcher(prefix);
        String heal = m.find() ? m.group() : "";
        List<Integer> head = tok.encode(facts);
        if (head.size() > model.ctx / 2) head = head.subList(0, model.ctx / 2);
        List<Integer> body = tok.encode(prefix.substring(0, prefix.length() - heal.length()));
        int room = model.ctx - maxTokens - head.size() - 1;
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
        StringBuilder added = new StringBuilder();
        for (int step = 0; step < maxTokens && n < model.ctx && !cancelled; step++) {
            float[] logits = model.logits(states[n - 1]);
            boolean[] allowed = allowed(facts, typed + added, heal);
            float top = -Float.MAX_VALUE;
            int best = -1;
            for (int i = 0; i < logits.length; i++) {
                if ((allowed == null || allowed[i]) && logits[i] > top) {
                    top = logits[i];
                    best = i;
                }
            }
            if (best <= Tokenizer.BOS || best == Tokenizer.NEWLINE) break;
            double sum = 0;
            for (int i = 0; i < logits.length; i++) {
                if (allowed == null || allowed[i]) sum += Math.exp(logits[i] - top);
            }
            if (1 / sum < minProbability) break;
            String text = tok.text[best];
            if (!heal.isEmpty()) {
                int used = Math.min(heal.length(), text.length());
                heal = heal.substring(used);
                text = text.substring(used);
            }
            added.append(text);
            feed(best, n++);
        }
        return added.toString();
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
