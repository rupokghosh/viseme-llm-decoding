"""Perfect-lip-reader decode test, "ask" version, for Claude models.

The model is shown the look-alike list for every word and returns one choice per
position. By default the answer is constrained with a JSON schema whose fields only
allow words from each list, so the model cannot write a word that is not an option.

The key is read from ANTHROPIC_API_KEY in the environment or in .env in this folder.
It is never printed. A hard dollar cap (--max_cost) stops the run before it overspends.

Usage:
  python decode_claude.py --corpus pi --model claude-haiku-5-5 --n 2
  python decode_claude.py --corpus pi --model claude-sonnet-5-5 --n 20 --effort low --max_cost 1
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic

import lipceil as L
from decode import RESULTS, load
from prompting import SYSTEM, build_prompt, parse

# dollars per million tokens (input, output), standard rates
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
FULL_RUN_REQUESTS = 1740  # 900 sentences without context plus the ones that have context


def load_key():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    p = os.path.join(L.ROOT, ".env")
    if os.path.exists(p):
        for line in open(p):
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                v = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
                # a paste that landed twice leaves two keys glued together: keep the last one
                os.environ["ANTHROPIC_API_KEY"] = v[max(v.rfind("sk-ant-"), 0):]
                return
    sys.exit("No key found. Put a line ANTHROPIC_API_KEY=... in a .env file in this folder")


def schema_for(cands):
    props = {f"w{i + 1}": {"type": "string", "enum": c} for i, c in enumerate(cands)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def ask(client, model, prompt, cands, effort, constrain):
    """Returns (chosen words, usage dict, note). note is '' when the answer is complete."""
    cfg = {"effort": effort} if effort else {}
    n = len(cands)
    system = SYSTEM
    if constrain:
        cfg["format"] = {"type": "json_schema", "schema": schema_for(cands)}
        system = SYSTEM.replace("a JSON array of the chosen words in order, one word per position",
                                "a JSON object with one field per position (w1, w2, ...)")
    try:
        r = client.messages.create(model=model, max_tokens=16000, system=system,
                                   messages=[{"role": "user", "content": prompt}], output_config=cfg)
    except anthropic.BadRequestError as e:
        if constrain:  # schema too large or not accepted: fall back to a free answer
            words, u, note = ask(client, model, prompt, cands, effort, False)
            return words, u, note or "free"
        return ["<none>"] * n, {}, f"bad request: {e.message[:80]}"
    except anthropic.RateLimitError:
        return ["<none>"] * n, {}, "rate limited"
    except anthropic.APIStatusError as e:
        return ["<none>"] * n, {}, f"api error {e.status_code}"
    except anthropic.APIConnectionError:
        return ["<none>"] * n, {}, "network error"
    u = {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}
    text = next((b.text for b in r.content if b.type == "text"), "")
    if r.stop_reason in ("refusal", "max_tokens"):
        return ["<none>"] * n, u, r.stop_reason
    if constrain:
        try:
            d = json.loads(text)
            return [str(d.get(f"w{i + 1}", "<none>")) for i in range(n)], u, ""
        except ValueError:
            return ["<none>"] * n, u, "bad json"
    words, ok = parse(text, n)
    return words, u, "" if ok else "bad format"


def run(a):
    load_key()
    client = anthropic.Anthropic(max_retries=8)
    items = load(a.corpus, a.n)
    if a.context:
        items = [it for it in items if it["context"]]
    lex = set(L.general_lexicon())
    for it in load(a.corpus, 10**9):
        lex.update(it["words"])
    idx = L.build_index(lex, a.map)
    jobs = []
    for it in items:
        cands = [list(idx.get(L.true_key(w, a.map), [])) for w in it["words"]]
        jobs.append((it, cands, build_prompt(a.corpus, cands, it["context"] if a.context else "")))
    pin, pout = PRICE[a.model]
    spent, lock, t0 = [0.0], threading.Lock(), time.time()

    def work(k):
        it, cands, prompt = jobs[k]
        with lock:
            if spent[0] >= a.max_cost:
                return ["<none>"] * len(cands), {}, "skipped: cost cap"
        words, u, note = ask(client, a.model, prompt, cands, a.effort, not a.free)
        with lock:
            spent[0] += (u.get("input_tokens", 0) * pin + u.get("output_tokens", 0) * pout) / 1e6
        return words, u, note

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        replies = list(ex.map(work, range(len(jobs))))
    out, notes = [], {}
    err = tot = sent_ok = off_list = done = no_answer = no_answer_words = 0
    by_cat, usage = {}, {"input_tokens": 0, "output_tokens": 0}
    for (it, cands, _), (hyp, u, note) in zip(jobs, replies):
        if note:
            notes[note.split(":")[0]] = notes.get(note.split(":")[0], 0) + 1
        if note.startswith(("skipped", "rate limited", "api error", "network error", "bad request")):
            continue  # never reached the model: left out of the score and counted in notes
        done += 1
        words = it["words"]
        if note in ("refusal", "max_tokens"):
            no_answer += 1
            no_answer_words += len(words)
        off_list += sum(h not in c for h, c in zip(hyp, cands) if h != "<none>")
        wrong = [h != w for h, w in zip(hyp, words)]
        err += sum(wrong)
        tot += len(words)
        sent_ok += not any(wrong)
        for w_bad, c in zip(wrong, it["cats"]):
            b = by_cat.setdefault(c, [0, 0])
            b[0] += w_bad
            b[1] += 1
        for k in usage:
            usage[k] += u.get(k, 0)
        out.append({"id": it["id"], "ref": words, "hyp": hyp, "note": note})
    if not done:
        sys.exit(f"No request finished. Notes: {notes}")
    res = {"corpus": a.corpus, "lm": a.model, "method": "ask", "constrained": not a.free, "map": a.map, "lexicon": "open",
           "context": a.context, "hint": False, "effort": a.effort or "default", "sentences": done, "words": tot,
           "wer": round(100 * err / tot, 2), "sentence_exact": round(100 * sent_ok / done, 1),
           "no_answer_sentences": no_answer,
           "wer_answered": round(100 * (err - no_answer_words) / max(tot - no_answer_words, 1), 2),
           "off_list_words": off_list, "notes": notes,
           "wer_by_cat": {c: [round(100 * x / y, 1), y] for c, (x, y) in by_cat.items()}, "usage": usage,
           "output_tokens_per_sentence": round(usage["output_tokens"] / done),
           "cost_usd": round(spent[0], 4), "cost_per_sentence_usd": round(spent[0] / done, 5),
           "full_run_estimate_usd": round(spent[0] / done * FULL_RUN_REQUESTS, 2),
           "seconds": round(time.time() - t0)}
    os.makedirs(os.path.join(RESULTS, "runs_api"), exist_ok=True)
    tag = "_".join([a.corpus, a.model, a.map, "ctx" if a.context else "noctx", a.effort or "default",
                    "free" if a.free else "enum"])
    json.dump({"summary": res, "outputs": out}, open(os.path.join(RESULTS, "runs_api", tag + ".json"), "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="pi")
    ap.add_argument("--model", default="claude-haiku-5-5", choices=list(PRICE))
    ap.add_argument("--map", default="lee12")
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--effort", default="", help="low, medium, high, xhigh or max; empty keeps the model default")
    ap.add_argument("--free", action="store_true", help="plain JSON array answer, no schema constraint")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_cost", type=float, default=0.25, help="stop sending requests after this many dollars")
    run(ap.parse_args())
