"""Build the three test sets from the files that fetch_data.py puts in data/raw.

Usage: python build_corpora.py libri oasst pi

Every builder uses random.seed(0), so the same raw files give the same 300 sentences.
"""
import gzip
import json
import os
import random
import re
import sys

import lipceil as L

OUT = os.path.join(L.ROOT, "data", "corpora")
os.makedirs(OUT, exist_ok=True)
N = 300


def clean_ctx(text, max_words=100):
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[#*`|>\[\]()_]", " ", text)
    words = text.split()
    return " ".join(words[-max_words:])


def make_item(raw, ctx, src, i):
    if "```" in raw or raw.count("\n") > 3 or "http" in raw:
        return None
    sw = L.spoken_words(raw)
    if not sw or not (4 <= len(sw) <= 30):
        return None
    d = L.cmudict()
    for w, cat in sw:
        if cat == "word" and w not in d and L.zipf(w) < 2.5:
            return None  # likely a typo: a spoken prompt would not contain it
        if not L.word_prons(w):
            return None
    return {"id": f"{src}-{i}", "raw": raw.strip(), "words": [w for w, _ in sw],
            "cats": [c for _, c in sw], "context": ctx}


def oasst():
    """Follow-up user messages, with the assistant reply before them as context."""
    random.seed(0)
    items = []
    with gzip.open(os.path.join(L.RAW, "oasst_ready.trees.jsonl.gz"), "rt") as f:
        for line in f:
            t = json.loads(line)
            p = t["prompt"]
            if p.get("lang") != "en":
                continue
            for a in p.get("replies", []):
                if a.get("role") != "assistant":
                    continue
                for u in a.get("replies", []):
                    if u.get("role") == "prompter" and u.get("lang") == "en":
                        items.append((u["text"], a["text"]))
    random.shuffle(items)
    out = []
    for raw, ctx in items:
        it = make_item(raw, clean_ctx(ctx), "oasst", len(out))
        if it:
            out.append(it)
        if len(out) >= N:
            break
    return out


def libri():
    """LibriSpeech test-clean sentences (read books, CC BY 4.0), with the three
    utterances before them in the same chapter as context."""
    random.seed(0)
    chapters = {}
    for line in open(os.path.join(L.RAW, "librispeech_test_clean.jsonl")):
        r = json.loads(line)
        chapters.setdefault((r["speaker"], r["chapter"]), []).append((r["id"], r["text"].lower()))
    cands = []
    for key in sorted(chapters):
        sents = [t for _, t in sorted(chapters[key])]
        for i in range(3, len(sents)):
            cands.append((sents[i], " ".join(sents[i - 3:i])))
    random.shuffle(cands)
    out = []
    for raw, ctx in cands:
        it = make_item(raw, clean_ctx(ctx), "libri", len(out))
        if it:
            out.append(it)
        if len(out) >= N:
            break
    return out


def pi():
    """Real prompts typed to the pi coding agent, from the session files listed in
    data/pi_files.txt (Hugging Face: MaxDevv/real-pi-coding-agent-traces-sessions), with the
    agent's last message before them as context. At most 3 prompts per session."""
    import glob
    random.seed(0)
    files = sorted(glob.glob(os.path.join(L.RAW, "pi", "*.jsonl")))
    files = [f for f in files if "synthetic" not in os.path.basename(f)]
    random.shuffle(files)
    out, seen = [], set()
    for f in files:
        last_assistant, got = "", 0
        for line in open(f, encoding="utf-8", errors="ignore"):
            try:
                o = json.loads(line)
            except Exception:
                continue
            m = o.get("message")
            if not isinstance(m, dict):
                continue
            ct = m.get("content")
            if isinstance(ct, list):
                txt = " ".join(b.get("text", "") for b in ct if isinstance(b, dict) and b.get("type") == "text")
            else:
                txt = ct if isinstance(ct, str) else ""
            if m.get("role") == "assistant":
                if txt.strip():
                    last_assistant = txt
            elif m.get("role") == "user" and got < 3:
                if not txt.strip() or "<" in txt or txt.startswith("/"):
                    continue
                key = txt.strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                it = make_item(txt, clean_ctx(last_assistant), "pi", len(out))
                if it:
                    out.append(it)
                    got += 1
        if len(out) >= N:
            break
    return out[:N]


BUILDERS = {"libri": libri, "oasst": oasst, "pi": pi}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        items = BUILDERS[name]()
        with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        nw = sum(len(i["words"]) for i in items)
        cats = {}
        for i in items:
            for c in i["cats"]:
                cats[c] = cats.get(c, 0) + 1
        print(name, "items", len(items), "words", nw, "avg len", round(nw / max(1, len(items)), 1),
              "with ctx", sum(1 for i in items if i["context"]), cats)
        for it in items[:4]:
            print("   ", " ".join(it["words"]))
