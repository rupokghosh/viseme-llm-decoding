"""The prompt used when a model is asked to pick the words (prompted selection).

The model sees the homophene set of every word position and returns one word per position.
"""
import json
import re

KIND = {
    "oasst": "a message that a user typed to an AI assistant",
    "pi": "a message that a user typed to an AI coding assistant (file names are written as separate words, and short names may be spelled out letter by letter)",
}
CTX = {
    "oasst": "The assistant's previous message was:\n\"{ctx}\"\n\n",
    "pi": "The assistant's previous message was:\n\"{ctx}\"\n\n",
}
SYSTEM = (
    "You recover a sentence from a perfect lip reading. For every word position you get the "
    "complete list of words that look identical on the lips. The true word is always in the list. "
    "Choose exactly one option per position so that the whole sentence is the most likely thing "
    "the person said. The sentence is in lowercase with no punctuation and numbers are spelled out. "
    "Reply with only a JSON array of the chosen words in order, one word per position. "
    "Copy each word exactly from its list. Do not add, drop or change words."
)



def build_prompt(corpus, cand_lists, ctx):
    lines = [f"{i + 1}: " + " | ".join(c) for i, c in enumerate(cand_lists)]
    head = (CTX[corpus].format(ctx=ctx) if ctx else "") + f"The sentence is {KIND[corpus]}. It has {len(cand_lists)} words.\n\n"
    return head + "Options for each word:\n" + "\n".join(lines)


def parse(text, n):
    m = re.search(r"\[.*\]", text or "", flags=re.S)
    try:
        out = [str(x).strip().lower() for x in json.loads(m.group(0))] if m else []
    except ValueError:
        out = []
    return (out + ["<none>"] * n)[:n], len(out) == n

