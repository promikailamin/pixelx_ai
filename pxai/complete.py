"""Line completion the way the phone does it (greedy, with token healing) and how good it is."""
import random
import re

import torch

from tokenizer import BOS

NEWLINE = 10
HEAL = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z]+| +)$")


def complete(model, tok, header, prefix, max_tokens=24, min_prob=0.3):
    """Returns the rest of the cursor line, as far as the model is sure enough."""
    ctx = model.config["ctx"]
    m = HEAL.search(prefix)
    heal = m.group() if m else ""
    head = tok.encode(header)[:ctx // 2]
    body = tok.encode(prefix[:len(prefix) - len(heal)][-4000:])
    room = ctx - max_tokens - len(head) - 1
    if len(body) > room:
        start = len(body) - room
        while start < len(body) and body[start - 1] != NEWLINE:
            start += 1
        body = body[start:] if start < len(body) else body[-room:]
    ids = [BOS] + head + body
    out = ""
    for _ in range(max_tokens):
        with torch.no_grad():
            p = model(torch.tensor([ids]))[0, -1].softmax(-1)
        if heal:
            mask = torch.tensor([bool(t) and (t.startswith(heal) or heal.startswith(t)) for t in tok.text])
            p = p * mask[:p.numel()]
            p = p / p.sum().clamp_min(1e-9)
        prob, best = p.max(-1)
        best = int(best)
        if best in (BOS, NEWLINE) or float(prob) < min_prob:
            break
        ids.append(best)
        text = tok.text[best]
        if heal:
            used = min(len(heal), len(text))
            heal, text = heal[used:], text[used:]
        out += text
    return out


def samples(records, tok, count, seed=1):
    """(header, prefix, rest of line) triples cut at random places of held-out files."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        header, body = rng.choice(records)
        lines = tok.decode(body.tolist()).split("\n")
        if len(lines) < 8:
            continue
        row = rng.randrange(3, len(lines))
        line = lines[row]
        indent = len(line) - len(line.lstrip())
        if len(line.strip()) < 12:
            continue
        col = rng.randrange(indent + 3, len(line) - 3)
        out.append((tok.decode(header.tolist()), "\n".join(lines[:row] + [line[:col]]), line[col:]))
    return out


def score(model, tok, records, count=300, thresholds=(0.3, 0.6)):
    report = {}
    cases = samples(records, tok, count)
    for t in thresholds:
        shown = right = whole = 0
        for header, prefix, rest in cases:
            got = complete(model, tok, header, prefix, min_prob=t)
            if got.strip():
                shown += 1
                right += rest.startswith(got)
                whole += got == rest
        report[str(t)] = dict(
            shown=round(shown / count, 3),
            correct_when_shown=round(right / max(shown, 1), 3),
            whole_line=round(whole / count, 3),
        )
    return report
