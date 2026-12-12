"""Bridge test: a local chat model plays the "ask" version of the game.

Same prompt as decode_claude.py, but the model runs on this machine
(MLX). Used to compare asking against scoring with the model family held the same.

Usage: python decode_ask_local.py --corpus pi --n 100
"""
import argparse
import json
import os
import time

import lipceil as L
from decode import RESULTS, load
from prompting import SYSTEM, build_prompt, parse


def forced_answer(model, tok, prompt_ids, cands):
    """Write the answer as a JSON list where each word must come from its look-alike list.
    At every step only tokens that continue an allowed word can be chosen, and the most
    likely one is taken. This is the local version of a schema-limited answer."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    cache = make_prompt_cache(model)

    def step(ids):
        return np.array(model(mx.array([ids]), cache=cache)[0, -1, :].astype(mx.float32))

    logits = step(list(prompt_ids) + enc('["'))
    sep, close = enc('", "'), enc('"]')
    hyp = []
    for i, c in enumerate(cands):
        end = sep if i < len(cands) - 1 else close
        c = c or ["unk"]
        paths = {tuple(enc(w)) + (end[0],): w for w in c}
        node = ()
        while node not in paths:
            allowed = list({p[len(node)] for p in paths if p[:len(node)] == node})
            pick = allowed[int(np.argmax(logits[allowed]))]
            node += (pick,)
            logits = step([pick])
        hyp.append(paths[node])
        if len(end) > 1:
            logits = step(end[1:])
    return hyp


def run(a):
    from mlx_lm import generate, load as mlx_load
    model, tok = mlx_load(a.model)
    items = load(a.corpus, a.n)
    lex = set(L.general_lexicon())
    for it in load(a.corpus, 10**9):
        lex.update(it["words"])
    idx = L.build_index(lex, a.map)
    out, t0 = [], time.time()
    err = tot = sent_ok = off_list = bad = 0
    for n, it in enumerate(items):
        words = it["words"]
        cands = [list(idx.get(L.true_key(w, a.map), [])) for w in words]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(a.corpus, cands, "")}]
        if a.forced:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
            hyp, ok = forced_answer(model, tok, ids, cands), True
        else:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            text = generate(model, tok, prompt=prompt, max_tokens=6 * len(words) + 40, verbose=False)
            hyp, ok = parse(text, len(words))
        bad += not ok
        off_list += sum(h not in c for h, c in zip(hyp, cands))
        wrong = [h != w for h, w in zip(hyp, words)]
        err += sum(wrong)
        tot += len(words)
        sent_ok += not any(wrong)
        out.append({"id": it["id"], "ref": words, "hyp": hyp})
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(items)}  WER {100*err/tot:.1f}%  {time.time()-t0:.0f}s", flush=True)
    res = {"corpus": a.corpus, "lm": a.model, "method": "ask, limited to lists" if a.forced else "ask", "map": a.map, "lexicon": "open", "context": False,
           "hint": False, "sentences": len(items), "words": tot, "wer": round(100 * err / tot, 2),
           "sentence_exact": round(100 * sent_ok / len(items), 1), "bad_format_sentences": bad,
           "off_list_words": off_list, "seconds": round(time.time() - t0)}
    os.makedirs(os.path.join(RESULTS, "runs_api"), exist_ok=True)
    tag = "_".join([a.corpus, a.model.split("/")[-1], a.map, "noctx", "localforced" if a.forced else "localask"])
    json.dump({"summary": res, "outputs": out}, open(os.path.join(RESULTS, "runs_api", tag + ".json"), "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="pi")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    ap.add_argument("--map", default="lee12")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--forced", action="store_true")
    run(ap.parse_args())
