"""Collect every finished run into results/summary.md and results/summary.json.

Numbers are the share of words picked wrong. Word boundaries are known, so every
error is a substitution. Intervals are 95% bootstrap over sentences.
"""
import glob
import json
import os

import lipceil as L
from analyze import ci, per_sentence, split_errors, wer

R = os.path.join(L.ROOT, "results")
SMALL = "Qwen2.5-0.5B-4bit"
MID = "Qwen2.5-3B-4bit"
CORPORA = ("libri", "oasst", "pi")
NAMES = {"libri": "Book sentences read aloud (LibriSpeech)", "oasst": "Prompts to a chat assistant",
         "pi": "Prompts to a coding agent"}
MAPS = ["phoneme39", "fine22", "lee13", "lee12", "jeffers12", "jeffers11", "coarse8"]
MAP_NAMES = {"phoneme39": "39 sounds (perfect microphone)", "fine22": "22 shapes", "lee13": "13 shapes (Lee and Yook)",
             "lee12": "12 shapes (Lee and Yook, ah merged)", "jeffers12": "12 shapes (Jeffers and Barley, r/w split)",
             "jeffers11": "11 shapes (Jeffers and Barley)", "coarse8": "8 shapes"}


def load_dir(d):
    runs = []
    for f in sorted(glob.glob(os.path.join(R, d, "*.json"))):
        r = json.load(open(f))
        s = r["summary"]
        s["lm_short"] = s["lm"].split("/")[-1]
        s["ps"] = per_sentence(r)
        s["raw"] = r
        s["file"] = os.path.basename(f)
        s.setdefault("method", "scoring" if d == "runs" else "ask")
        s.setdefault("lexicon", "open")
        runs.append(s)
    return runs


def find(runs, **kw):
    out = [r for r in runs if all(r.get(k) == v for k, v in kw.items())]
    return max(out, key=lambda r: r["sentences"]) if out else None


def pct(x):
    return "" if x is None else f"{x:.1f}%"


def on(r, ids):
    """Word error of run r on the given sentence ids, or None if some are missing."""
    if r is None or not ids or not all(i in r["ps"] for i in ids):
        return None
    return round(wer(r["ps"], ids), 2)


def main():
    runs = load_dir("runs") + load_dir("runs_api")
    noisy = load_dir("runs_noisy")
    lines = []
    data = {"main": [], "ask": [], "bridge": [], "maps": [], "cats": [], "noise": [], "lexicon": []}

    # ---------------------------------------------------------------- 1. main
    for mp in ("lee12", "lee13"):
        lines += [f"\n## 1{'a' if mp == 'lee12' else 'b'}. Main result with {MAP_NAMES[mp]} (Qwen 0.5B scoring, 300 sentences per set)\n",
                  "| Text | Most common word, no AI | No context | With context (same sentences) | Whole sentence right (no context / context) | Same-sound words | Look-alike only |",
                  "|---|---|---|---|---|---|---|"]
        for c in CORPORA:
            uni = find(runs, corpus=c, lm_short="unigram", map=mp, lexicon="open")
            a = find(runs, corpus=c, lm_short=SMALL, map=mp, lexicon="open", context=False, hint=False)
            b = find(runs, corpus=c, lm_short=SMALL, map=mp, lexicon="open", context=True, hint=False)
            if not a or a["sentences"] < 250:
                continue
            same, other = split_errors(a["raw"])
            row = {"corpus": c, "map": mp, "unigram": uni and round(wer(uni["ps"]), 2), "noctx": round(wer(a["ps"]), 2),
                   "noctx_ci": [round(x, 2) for x in ci(a["ps"])], "sentence_exact": a["sentence_exact"],
                   "same_sound": round(same, 2), "lookalike_only": round(other, 2),
                   "search_miss": a.get("search_error_sentences")}
            cell = ""
            if b:
                ids = [i for i in b["ps"] if i in a["ps"]]
                row.update(ctx=round(wer(b["ps"], ids), 2), noctx_same=round(wer(a["ps"], ids), 2),
                           ctx_ci=[round(x, 2) for x in ci(b["ps"], ids)], ctx_sentence_exact=b["sentence_exact"], ctx_n=len(ids))
                row["ctx_relative_drop"] = round(100 * (1 - row["ctx"] / row["noctx_same"]), 0)
                cell = (f"{row['noctx_same']:.1f}% to {row['ctx']:.1f}% ({row['ctx_ci'][0]:.1f} to {row['ctx_ci'][1]:.1f}, "
                        f"n={len(ids)}, {row['ctx_relative_drop']:.0f}% fewer)")
            data["main"].append(row)
            lines.append(f"| {NAMES[c]} | {pct(row['unigram'])} | {row['noctx']:.1f}% ({row['noctx_ci'][0]:.1f} to {row['noctx_ci'][1]:.1f}) | {cell} | "
                         f"{pct(row['sentence_exact'])} / {pct(row.get('ctx_sentence_exact'))} | {pct(row['same_sound'])} | {pct(row['lookalike_only'])} |")

    # ---------------------------------------------------------------- 2. Claude
    lines += ["\n## 2. Claude asked to pick, answers limited to the lists (coding prompts, no context, 12 shapes)\n",
              "| Guesser | Words wrong | Words wrong, answered sentences only | Sentences refused | Cost |", "|---|---|---|---|---|"]
    a0 = find(runs, corpus="pi", lm_short=SMALL, map="lee12", lexicon="open", context=False, hint=False)
    if a0:
        lines.append(f"| Qwen 0.5B on a laptop, scoring | {wer(a0['ps']):.1f}% | | 0 | free |")
    for m, nm in (("claude-sonnet-5-5", "Claude Sonnet 5.5, asked"), ("claude-haiku-5-5", "Claude Haiku 5.5, asked")):
        a = find(runs, corpus="pi", lm_short=m, context=False)
        if not a or a["sentences"] < 250:
            continue
        row = {"lm": m, "wer": round(wer(a["ps"]), 2), "ci": [round(x, 2) for x in ci(a["ps"])], "answered": a.get("wer_answered"),
               "refused": a.get("no_answer_sentences"), "cost": a.get("cost_usd"), "n": a["sentences"]}
        data["ask"].append(row)
        lines.append(f"| {nm} | {row['wer']:.1f}% ({row['ci'][0]:.1f} to {row['ci'][1]:.1f}) | {pct(row['answered'])} | {row['refused']} | ${row['cost']:.2f} |")

    # ---------------------------------------------------------------- 3. bridge
    cols = [("Qwen 0.5B, scoring", dict(lm_short=SMALL, method="scoring")), ("Qwen 3B, scoring", dict(lm_short=MID, method="scoring")),
            ("Qwen 3B chat, asked freely", dict(lm_short="Qwen2.5-3B-Instruct-4bit", method="ask")),
            ("Qwen 3B chat, asked, limited to lists", dict(lm_short="Qwen2.5-3B-Instruct-4bit", method="ask, limited to lists")),
            ("Qwen 7B chat, asked freely", dict(lm_short="Qwen2.5-7B-Instruct-4bit", method="ask")),
            ("Qwen 7B chat, asked, limited to lists", dict(lm_short="Qwen2.5-7B-Instruct-4bit", method="ask, limited to lists")),
            ("Claude Haiku 5.5, asked, limited to lists", dict(lm_short="claude-haiku-5-5")),
            ("Claude Sonnet 5.5, asked, limited to lists", dict(lm_short="claude-sonnet-5-5"))]
    lines += ["\n## 3. Scoring against asking on the same 100 sentences (no context, 12 shapes)\n",
              "| Guesser | Chat prompts | Coding prompts |", "|---|---|---|"]
    ids_by = {}
    for c in ("oasst", "pi"):
        base = find(runs, corpus=c, lm_short=MID, map="lee12", lexicon="open", context=False, hint=False)
        ids_by[c] = list(base["ps"]) if base else []
    for name, kw in cols:
        row = {"guesser": name}
        for c in ("oasst", "pi"):
            r = find(runs, corpus=c, map="lee12", lexicon="open", context=False, hint=False, **kw)
            row[c] = on(r, ids_by[c])
        data["bridge"].append(row)
        lines.append(f"| {name} | {pct(row['oasst'])} | {pct(row['pi'])} |")

    # ---------------------------------------------------------------- 4. tables
    lines += ["\n## 4. How much the camera sees (first 150 sentences, no context)\n",
              "| Text | Guesser | " + " | ".join(MAP_NAMES[m] for m in MAPS) + " |", "|---|---|" + "---|" * len(MAPS)]
    for c in CORPORA:
        ref = find(runs, corpus=c, lm_short=SMALL, map="coarse8", lexicon="open", context=False, hint=False)
        if not ref:
            continue
        ids = list(ref["ps"])
        for m, nm in (("unigram", "Most common word, no AI"), (SMALL, "Qwen 0.5B, scoring")):
            cells = []
            for mp in MAPS:
                r = find(runs, corpus=c, lm_short=m, map=mp, lexicon="open", context=False, hint=False)
                v = on(r, ids)
                if v is not None:
                    data["maps"].append({"corpus": c, "lm": m, "map": mp, "classes": len(set(L.INV[mp].values())), "wer": v})
                cells.append(pct(v))
            lines.append(f"| {NAMES[c]} | {nm} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 5. word types
    lines += ["\n## 5. Error by word type (Qwen 0.5B, 12 shapes, no context)\n",
              "| Text | ordinary words | numbers | identifiers | spelled letters |", "|---|---|---|---|---|"]
    for c in CORPORA:
        a = find(runs, corpus=c, lm_short=SMALL, map="lee12", lexicon="open", context=False, hint=False)
        if not a or a["sentences"] < 250:
            continue
        w = a["wer_by_cat"]
        data["cats"].append({"corpus": c, **w})
        g = lambda k: f"{w[k][0]:.1f}% (n={w[k][1]})" if k in w else ""
        lines.append(f"| {NAMES[c]} | {g('word')} | {g('number')} | {g('ident')} | {g('acronym')} |")

    # ---------------------------------------------------------------- 6. noise
    lines += ["\n## 6. Imperfect camera: some mouth shapes replaced by a wrong one (100 sentences, 12 shapes)\n",
              "| Text | Shapes wrong | Words with a wrong shape | Most likely word, no AI | Qwen 0.5B, no context | Qwen 0.5B, with context | True word still in the list | Search misses (no context / context) |",
              "|---|---|---|---|---|---|---|---|"]
    for c in ("oasst", "pi"):
        for p in (0.0, 0.05, 0.1, 0.2):
            if p == 0:
                a_n = find(noisy, corpus=c, lm_short=SMALL, noise=0.05, context=False)
                b_n = find(noisy, corpus=c, lm_short=SMALL, noise=0.05, context=True)
                if not a_n:
                    continue
                a = find(runs, corpus=c, lm_short=SMALL, map="lee12", lexicon="open", context=False, hint=False)
                b = find(runs, corpus=c, lm_short=SMALL, map="lee12", lexicon="open", context=True, hint=False)
                u = find(runs, corpus=c, lm_short="unigram", map="lee12", lexicon="open")
                row = {"corpus": c, "noise": 0, "no_ai": on(u, list(a_n["ps"])), "noctx": on(a, list(a_n["ps"])),
                       "ctx": on(b, list(b_n["ps"])) if b_n else None, "changed": 0.0, "in_list": 100.0}
                sm = ""
            else:
                a = find(noisy, corpus=c, lm_short=SMALL, noise=p, context=False)
                b = find(noisy, corpus=c, lm_short=SMALL, noise=p, context=True)
                if not a:
                    continue
                row = {"corpus": c, "noise": p, "no_ai": a["wer_no_ai"], "noctx": a["wer"], "ctx": b and b["wer"],
                       "changed": a["words_with_a_wrong_shape"], "in_list": a["true_word_in_list"]}
                sm = f"{a['search_error_sentences']:.0f}% / " + (f"{b['search_error_sentences']:.0f}%" if b else "")
            data["noise"].append(row)
            lines.append(f"| {NAMES[c]} | {100 * p:.0f}% | {pct(row['changed'])} | {pct(row['no_ai'])} | {pct(row['noctx'])} | {pct(row['ctx'])} | {pct(row['in_list'])} | {sm} |")

    # ---------------------------------------------------------------- 7. dictionary
    lines += ["\n## 7. Dictionary without the words of the test set (Qwen 0.5B, 12 shapes, no context, first 150 sentences)\n",
              "| Text | Dictionary includes every test word | General dictionary only (49,240 words) |", "|---|---|---|"]
    for c in CORPORA:
        g = find(runs, corpus=c, lm_short=SMALL, map="lee12", lexicon="general", context=False, hint=False)
        o = find(runs, corpus=c, lm_short=SMALL, map="lee12", lexicon="open", context=False, hint=False)
        if not g:
            continue
        ids = list(g["ps"])
        row = {"corpus": c, "open": on(o, ids), "general": round(wer(g["ps"]), 2)}
        data["lexicon"].append(row)
        lines.append(f"| {NAMES[c]} | {pct(row['open'])} | {pct(row['general'])} |")

    open(os.path.join(R, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(data, open(os.path.join(R, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
