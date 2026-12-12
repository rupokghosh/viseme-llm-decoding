"""Dictionary count: how often does a word have look-alike twins on the lips?

No language model here. For every word in a text set we look up how many other
words share its mouth-shape sequence, and whether the most common word in that
group is the right one (a lip reader that guesses with word frequency only).
"""
import json
import os
import statistics
import sys

import lipceil as L

CORPORA = os.path.join(L.ROOT, "data", "corpora")


def load(name):
    return [json.loads(l) for l in open(os.path.join(CORPORA, name + ".jsonl"))]


def lexicon_for(items, kind):
    lex = set(L.general_lexicon())
    if kind == "open":
        for it in items:
            lex.update(it["words"])
    return lex


def run(names):
    rows = []
    for name in names:
        items = load(name)
        gen = L.general_lexicon()
        toks = [(w, c) for it in items for w, c in zip(it["words"], it["cats"])]
        oov = sum(1 for w, _ in toks if w not in gen) / len(toks)
        for kind in ("open", "general"):
            lex = lexicon_for(items, kind)
            for m in L.MAPS:
                idx = L.build_index(lex, m)
                sizes, amb, uni_ok = [], 0, 0
                for w, c in toks:
                    cands = idx.get(L.true_key(w, m), [])
                    sizes.append(len(cands))
                    amb += len(cands) > 1
                    uni_ok += bool(cands) and cands[0] == w
                rows.append({"corpus": name, "lexicon": kind, "map": m, "tokens": len(toks),
                             "oov_general": round(100 * oov, 2),
                             "ambiguous_pct": round(100 * amb / len(toks), 1),
                             "median_group": statistics.median(sizes),
                             "mean_group": round(statistics.mean(sizes), 1),
                             "freq_only_error_pct": round(100 * (1 - uni_ok / len(toks)), 1)})
    return rows


if __name__ == "__main__":
    names = sys.argv[1:] or ["libri", "oasst", "pi"]
    rows = run(names)
    os.makedirs(os.path.join(L.ROOT, "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(L.ROOT, "results", "stats.json"), "w"), indent=1)
    print(f"{'corpus':7}{'lexicon':9}{'map':11}{'ambig%':>8}{'median':>8}{'mean':>8}{'freq-only err%':>16}{'oov%':>7}")
    for r in rows:
        print(f"{r['corpus']:7}{r['lexicon']:9}{r['map']:11}{r['ambiguous_pct']:>8}{r['median_group']:>8}"
              f"{r['mean_group']:>8}{r['freq_only_error_pct']:>16}{r['oov_general']:>7}")
    idx = L.build_index(L.general_lexicon(), "lee12")
    for w in ["bug", "fix", "the", "parser", "merge", "main", "test", "commit"]:
        print(w, "->", idx.get(L.true_key(w, "lee12"), [])[:14])
