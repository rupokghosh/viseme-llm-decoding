"""Imperfect-camera test.

Same game as decode.py, but the camera now gets some mouth shapes wrong: each shape
is replaced by a random other shape with probability --noise. Word boundaries and
the number of shapes per word stay correct. The decoder knows the noise level. For
every word it considers all words with the same number of shapes, scores how well
each fits the shapes seen, keeps the exact matches plus the --extra best others,
and lets the language model choose.

Usage: python decode_noisy.py --corpus oasst --lm mlx-community/Qwen2.5-0.5B-4bit --noise 0.1
"""
import argparse
import json
import math
import os
import time
import zlib

import numpy as np

import lipceil as L
from decode import HEADERS, LM, RESULTS, decode_sentence, load, sentence_score

LN10 = math.log(10)


class ShapeIndex:
    def __init__(self, lex, map_name):
        self.map = map_name
        self.classes = sorted(set(L.INV[map_name].values()))
        self.cid = {c: i for i, c in enumerate(self.classes)}
        tmp = {}
        for w in lex:
            for p in L.word_prons(w):
                if p:
                    k = [self.cid[c] for c in L.viseme_key(p, map_name).split()]
                    ws, ks = tmp.setdefault(len(k), ([], []))
                    ws.append(w)
                    ks.append(k)
        self.by_len = {n: (ws, np.array(ks, dtype=np.int16), np.array([L.zipf(w) for w in ws]) * LN10)
                       for n, (ws, ks) in tmp.items()}

    def true_shapes(self, word):
        k = L.true_key(word, self.map)
        return None if k is None else np.array([self.cid[c] for c in k.split()], dtype=np.int16)

    def observe(self, shapes, noise, seed):
        """The same random draws are used at every noise level, so a shape that is wrong
        at 5% is also wrong at 10% and 20%."""
        rng = np.random.default_rng(zlib.crc32(seed.encode()))
        u = rng.random(len(shapes))
        shift = rng.integers(1, len(self.classes), len(shapes))
        return np.where(u < noise, (shapes + shift) % len(self.classes), shapes).astype(np.int16)

    def candidates(self, obs, noise, extra):
        """Returns (words, fit) where fit is the log-probability of seeing obs if the word was said."""
        if len(obs) not in self.by_len:
            return [], np.zeros(0)
        ws, ks, uni = self.by_len[len(obs)]
        d = (ks != obs).sum(1)
        if noise <= 0:
            fit = np.where(d == 0, 0.0, -np.inf)
        else:
            fit = d * math.log(noise / (len(self.classes) - 1)) + (len(obs) - d) * math.log(1 - noise)
        chosen = {}
        for i in np.flatnonzero(d == 0):
            chosen.setdefault(ws[i], 0.0 if noise <= 0 else float(fit[i]))
        if noise > 0 and extra > 0:
            rank = fit + uni
            top = np.argsort(-rank)[: extra * 3 + len(chosen)]
            added = 0
            for i in top:
                if added >= extra:
                    break
                if ws[i] not in chosen:
                    chosen[ws[i]] = float(fit[i])
                    added += 1
        words = sorted(chosen, key=lambda w: -(chosen[w] + L.zipf(w) * LN10))
        return words, np.array([chosen[w] for w in words])


def run(a):
    items = load(a.corpus, a.n)
    if a.context:
        items = [it for it in items if it["context"]]
    lex = set(L.general_lexicon())
    for it in load(a.corpus, 10**9):
        lex.update(it["words"])
    idx = ShapeIndex(lex, a.map)
    lm = None if a.lm == "unigram" else LM(a.lm)
    plain, withctx = HEADERS[a.corpus]
    out, t0 = [], time.time()
    err = uni_err = tot = sent_ok = search_err = in_list = changed = 0
    for n, it in enumerate(items):
        words = it["words"]
        cand_lists, fits = [], []
        for wi, w in enumerate(words):
            shapes = idx.true_shapes(w)
            if shapes is None:
                cand_lists.append([])
                fits.append(np.zeros(0))
                continue
            obs = idx.observe(shapes, a.noise, f"{it['id']}:{wi}")
            changed += bool((obs != shapes).any())
            c, f = idx.candidates(obs, a.noise, a.extra)
            cand_lists.append(c)
            fits.append(f)
        in_list += sum(w in c for w, c in zip(words, cand_lists))
        uni = [c[0] if c else "<unk>" for c in cand_lists]  # best fit times word frequency, no AI
        uni_err += sum(h != w for h, w in zip(uni, words))
        if lm is None:
            hyp = uni
        else:
            head = withctx.format(ctx=it["context"]) if a.context else plain
            hyp = decode_sentence(lm, lm.enc(head), cand_lists, beam=a.beam, priors=fits)[0]
        wrong = [h != w for h, w in zip(hyp, words)]
        err += sum(wrong)
        tot += len(words)
        sent_ok += not any(wrong)
        missed = False
        if lm is not None and any(wrong) and all(w in c for w, c in zip(words, cand_lists)):
            fit_of = lambda ws: sum(float(f[c.index(w)]) for w, c, f in zip(ws, cand_lists, fits))
            missed = sentence_score(lm, words) + fit_of(words) > sentence_score(lm, hyp) + fit_of(hyp) + 1e-3
            search_err += missed
        out.append({"id": it["id"], "ref": words, "hyp": hyp, "search_error": bool(missed)})
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(items)}  WER {100*err/tot:.1f}%  {time.time()-t0:.0f}s", flush=True)
    res = {"corpus": a.corpus, "lm": a.lm, "map": a.map, "context": a.context, "noise": a.noise, "extra": a.extra,
           "beam": a.beam, "sentences": len(items), "words": tot, "wer": round(100 * err / tot, 2),
           "wer_no_ai": round(100 * uni_err / tot, 2), "sentence_exact": round(100 * sent_ok / len(items), 1),
           "words_with_a_wrong_shape": round(100 * changed / tot, 1),
           "true_word_in_list": round(100 * in_list / tot, 1),
           "search_error_sentences": round(100 * search_err / len(items), 1), "seconds": round(time.time() - t0)}
    os.makedirs(os.path.join(RESULTS, "runs_noisy"), exist_ok=True)
    tag = "_".join([a.corpus, a.lm.split("/")[-1], a.map, "ctx" if a.context else "noctx", f"noise{round(a.noise*100):02d}"])
    json.dump({"summary": res, "outputs": out}, open(os.path.join(RESULTS, "runs_noisy", tag + ".json"), "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="oasst")
    ap.add_argument("--lm", default="unigram")
    ap.add_argument("--map", default="lee12")
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--extra", type=int, default=40)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--beam", type=int, default=24)
    run(ap.parse_args())
