"""Perfect-lip-reader decode test.

The decoder is told the exact mouth-shape sequence of every word (word boundaries
known). For each word it gets the list of look-alike words and must pick one.
A language model scores the choices with a beam search. No video is involved.

Usage:
  python decode.py --corpus libri --lm mlx-community/Qwen2.5-0.5B-4bit --map lee12
  options: --context  --hint  --lexicon open|general|context  --n 300  --beam 8
"""
import argparse
import json
import os
import time

import numpy as np

import lipceil as L

CORPORA = os.path.join(L.ROOT, "data", "corpora")
RESULTS = os.path.join(L.ROOT, "results")

# Each header shows the model three example lines in the target style (lowercase, no
# punctuation, numbers spelled out) so that it expects a plain lowercase word next.
# The examples were written by hand and are not taken from the test sets.
_CHAT = """Messages that users typed to an AI assistant. Every message is written in lowercase with no punctuation and numbers are spelled out.

Message: what is the difference between a virus and a bacteria
Message: thanks can you make that shorter and add two examples
Message: ok now write it again as a poem for a five year old
"""
_CODE = """Messages that users typed to an AI coding assistant. Every message is written in lowercase with no punctuation, numbers are spelled out, and file names are written as separate words.

Message: the login test is still failing can you check the token refresh
Message: rename the helper in utils py to parse config and update the imports
Message: looks good now commit it and open a pr
"""
_BOOK = """Sentences from books read aloud, transcribed in lowercase with no punctuation and with numbers spelled out.

Sentence: he looked at her for a long moment and then turned back toward the house
Sentence: it was nearly dark when they reached the edge of the wood
Sentence: i do not know what you mean said the old man quietly
"""
_CTX_BOOK = '\nEarlier in this book: "{ctx}"\nThe next sentence of this book, transcribed the same way.\n'
_CTX_CHAT = '\nThe assistant said: "{ctx}"\nThe user\'s next message, written the same way.\n'
HEADERS = {
    "oasst": (_CHAT + "Message:", _CHAT + _CTX_CHAT + "Message:"),
    "pi": (_CODE + "Message:", _CODE + _CTX_CHAT + "Message:"),
    "libri": (_BOOK + "Sentence:", _BOOK + _CTX_BOOK + "Sentence:"),
}


def load(name, n):
    items = [json.loads(l) for l in open(os.path.join(CORPORA, name + ".jsonl"))]
    return items[:n]


class LM:
    def __init__(self, name):
        from mlx_lm import load as mlx_load
        import mlx.core as mx
        self.mx = mx
        self.model, self.tok = mlx_load(name)
        self._wt = {}

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def word_tokens(self, w):
        t = self._wt.get(w)
        if t is None:
            t = self._wt[w] = tuple(self.enc(" " + w))
        return t

    def set_header(self, ids):
        """Run the fixed text before the sentence once and keep its attention cache."""
        from mlx_lm.models.cache import make_prompt_cache
        mx = self.mx
        self._cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([ids]), cache=self._cache)
        sel = logits[0, -1, :].astype(mx.float32)
        self.header_lp = np.array(sel - mx.logsumexp(sel, axis=-1, keepdims=True))[None, :]
        self._state = []
        for c in self._cache:
            k, v, off = c.state
            self._state.append((k[..., :off, :], v[..., :off, :], off))
        mx.eval([x for st in self._state for x in st[:2]])

    def _expanded(self, n):
        from mlx_lm.models.cache import KVCache
        mx = self.mx
        out = []
        for k, v, off in self._state:
            c = KVCache()
            c.state = (mx.repeat(k, n, axis=0), mx.repeat(v, n, axis=0), off)
            out.append(c)
        return out

    def forward(self, seqs, positions):
        """seqs: token lists that come after the header (non-empty).
        positions: positions inside each seq to read. Returns log-prob arrays."""
        mx = self.mx
        T = max(len(s) for s in seqs)
        arr = np.zeros((len(seqs), T), dtype=np.int32)
        for i, s in enumerate(seqs):
            arr[i, :len(s)] = s
        logits = self.model(mx.array(arr), cache=self._expanded(len(seqs)))
        out = []
        for i, pos in enumerate(positions):
            sel = logits[i, mx.array(pos), :].astype(mx.float32)
            lp = sel - mx.logsumexp(sel, axis=-1, keepdims=True)
            out.append(np.array(lp))
        return out


def sentence_score(lm, words):
    """Log-probability of a word sequence after the current header."""
    toks = [t for w in words for t in lm.word_tokens(w)]
    s = float(lm.header_lp[0][toks[0]])
    if len(toks) > 1:
        lp = lm.forward([toks], [list(range(len(toks) - 1))])[0]
        s += sum(float(lp[j][toks[j + 1]]) for j in range(len(toks) - 1))
    return s


def decode_sentence(lm, header_ids, cand_lists, beam=8, chunk=64, max_rounds=8, priors=None):
    """Beam search over word positions. cand_lists[i] is the list of look-alike words.
    priors[i], if given, is an array of log-scores added to the candidates of position i
    (used by the imperfect-camera test for how well each word fits the shapes seen)."""
    lm.set_header(header_ids)
    beams = [(0.0, [], [])]
    for pi, cands in enumerate(cand_lists):
        if not cands:
            beams = [(s, t, w + ["<unk>"]) for s, t, w in beams]
            continue
        ctoks = [lm.word_tokens(c) for c in cands]
        first = np.array([t[0] for t in ctoks])
        if not beams[0][1]:
            lps = [lm.header_lp for _ in beams]
        else:
            lps = lm.forward([b[1] for b in beams], [[len(b[1]) - 1] for b in beams])
        exact, pending = [], []
        for bi, (score, toks, words) in enumerate(beams):
            ub = score + lps[bi][0][first]
            if priors is not None:
                ub = ub + priors[pi]
            for ci, t in enumerate(ctoks):
                if len(t) == 1:
                    exact.append((float(ub[ci]), bi, ci))
                else:
                    pending.append((float(ub[ci]), bi, ci))
        pending.sort(reverse=True)
        exact.sort(reverse=True)
        p = 0
        for _ in range(max_rounds):
            thr = exact[beam - 1][0] if len(exact) >= beam else -1e30
            batch = []
            while p < len(pending) and len(batch) < chunk and pending[p][0] > thr:
                batch.append(pending[p])
                p += 1
            if not batch:
                break
            seqs, poss = [], []
            for ub, bi, ci in batch:
                base = beams[bi][1]
                t = ctoks[ci]
                seqs.append(base + list(t[:-1]))
                poss.append([len(base) - 1 + j for j in range(1, len(t))])
            outs = lm.forward(seqs, poss)
            for (ub, bi, ci), lp in zip(batch, outs):
                t = ctoks[ci]
                extra = sum(float(lp[j - 1][t[j]]) for j in range(1, len(t)))
                exact.append((ub + extra, bi, ci))
            exact.sort(reverse=True)
        new = []
        for score, bi, ci in exact[:beam]:
            _, toks, words = beams[bi]
            new.append((score, toks + list(ctoks[ci]), words + [cands[ci]]))
        beams = new
    return [b[2] for b in beams]


def run(args):
    items = load(args.corpus, args.n)
    if args.context:
        items = [it for it in items if it["context"]]
    lex = set(L.general_lexicon())
    if args.lexicon == "open":
        for it in load(args.corpus, 10**9):
            lex.update(it["words"])
    base_idx = L.build_index(lex, args.map)
    lm = None if args.lm == "unigram" else LM(args.lm)
    plain, withctx = HEADERS[args.corpus]
    out, t0 = [], time.time()
    err = tot = sent_ok = top_ok = search_err = 0
    by_cat = {}
    for n, it in enumerate(items):
        words = it["words"]
        extra = {}
        if args.lexicon == "context":
            # words seen in the conversation so far are added to the vocabulary
            sw = L.spoken_words(it["context"]) or []
            for w, _ in sw:
                if w not in lex and L.word_prons(w):
                    for p in L.word_prons(w):
                        extra.setdefault(L.viseme_key(p, args.map), []).append(w)
        cand_lists = []
        for w in words:
            k = L.true_key(w, args.map)
            c = list(base_idx.get(k, []))
            for e in extra.get(k, []):
                if e not in c:
                    c.append(e)
            if args.hint:
                c = [x for x in c if x[0] == w[0]]
            cand_lists.append(c)
        if lm is None:
            hyps = [[c[0] if c else "<unk>" for c in cand_lists]]
        else:
            head = withctx.format(ctx=it["context"]) if args.context else plain
            hyps = decode_sentence(lm, lm.enc(head), cand_lists, beam=args.beam)
        hyp = hyps[0]
        wrong = [h != w for h, w in zip(hyp, words)]
        err += sum(wrong)
        tot += len(words)
        sent_ok += not any(wrong)
        top_ok += any(h == words for h in hyps)
        # a search error: the model scores the true sentence higher than its own answer,
        # so a wider search would have found it
        missed = False
        if lm is not None and any(wrong) and all(w in c for w, c in zip(words, cand_lists)):
            missed = sentence_score(lm, words) > sentence_score(lm, hyp) + 1e-3
            search_err += missed
        for w_bad, c in zip(wrong, it["cats"]):
            a = by_cat.setdefault(c, [0, 0])
            a[0] += w_bad
            a[1] += 1
        out.append({"id": it["id"], "ref": words, "hyp": hyp, "search_error": bool(missed)})
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(items)}  WER {100*err/tot:.1f}%  {time.time()-t0:.0f}s", flush=True)
    res = {"corpus": args.corpus, "lm": args.lm, "map": args.map, "lexicon": args.lexicon,
           "context": args.context, "hint": args.hint, "beam": args.beam, "sentences": len(items),
           "words": tot, "wer": round(100 * err / tot, 2),
           "sentence_exact": round(100 * sent_ok / len(items), 1),
           "truth_in_beam": round(100 * top_ok / len(items), 1),
           "search_error_sentences": round(100 * search_err / len(items), 1),
           "wer_by_cat": {c: [round(100 * a / b, 1), b] for c, (a, b) in by_cat.items()},
           "seconds": round(time.time() - t0)}
    os.makedirs(os.path.join(RESULTS, "runs"), exist_ok=True)
    tag = "_".join([args.corpus, args.lm.split("/")[-1], args.map, args.lexicon,
                    "ctx" if args.context else "noctx", "hint" if args.hint else "nohint"])
    json.dump({"summary": res, "outputs": out}, open(os.path.join(RESULTS, "runs", tag + ".json"), "w"))
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="libri")
    ap.add_argument("--lm", default="unigram")
    ap.add_argument("--map", default="lee12")
    ap.add_argument("--lexicon", default="open", choices=["open", "general", "context"])
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--hint", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--beam", type=int, default=8)
    run(ap.parse_args())
