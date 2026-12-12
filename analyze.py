"""Scoring helpers: word error rate, bootstrap interval, and the split of errors.

WER here is the share of words the decoder picked wrong. Word boundaries are known,
so every error is a substitution. Intervals are 95% bootstrap over sentences (seed 0).
"""
import random

import lipceil as L


def per_sentence(run):
    return {o["id"]: (sum(h != r for h, r in zip(o["hyp"], o["ref"])), len(o["ref"])) for o in run["outputs"]}


def same_sound(a, b):
    """True when two words share a pronunciation (its / it's, ok / okay)."""
    return bool({tuple(p) for p in L.word_prons(a)} & {tuple(p) for p in L.word_prons(b)})


def split_errors(run):
    """Share of words wrong, split into same-sound words and look-alike-only words."""
    same = other = n = 0
    for o in run["outputs"]:
        for h, r in zip(o["hyp"], o["ref"]):
            n += 1
            if h != r:
                if h != "<unk>" and same_sound(h, r):
                    same += 1
                else:
                    other += 1
    return 100 * same / n, 100 * other / n


def wer(ps, ids=None):
    ids = list(ids if ids is not None else ps)
    e = sum(ps[i][0] for i in ids)
    n = sum(ps[i][1] for i in ids)
    return 100 * e / n


def ci(ps, ids=None, reps=1000):
    rnd = random.Random(0)
    ids = list(ids if ids is not None else ps)
    vals = []
    for _ in range(reps):
        s = [ids[rnd.randrange(len(ids))] for _ in ids]
        vals.append(wer(ps, s))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps)]
