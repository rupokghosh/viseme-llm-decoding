"""Download the raw text files into data/raw. Every source is pinned to a fixed revision.

Usage:
  python fetch_data.py                 # everything (about 330 MB, most of it the coding sessions)
  python fetch_data.py cmudict oasst   # only the parts named: cmudict, oasst, libri, pi

Sources and licences:
  cmudict  CMU Pronouncing Dictionary (BSD 2-clause), github.com/cmusphinx/cmudict
  oasst    OpenAssistant oasst1 (Apache 2.0), Hugging Face OpenAssistant/oasst1
  libri    LibriSpeech test-clean transcripts (CC BY 4.0), Hugging Face openslr/librispeech_asr
  pi       coding-agent sessions, Hugging Face MaxDevv/real-pi-coding-agent-traces-sessions.
           Every session keeps the licence of its source dataset and most sources state none,
           so this repository does not redistribute that text. See README.md.
"""
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
UA = {"User-Agent": "research-script/1.0"}

CMUDICT = ("https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict",
           "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22")
OASST = ("https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/"
         "2023-04-12_oasst_ready.trees.jsonl.gz",
         "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7")
LIBRI_SHA = "2acf87baf0a0d7b677889072699f818e60ff83ec291421af00bcbd18a03a3743"
PI_REPO = "MaxDevv/real-pi-coding-agent-traces-sessions"
PI_REV = "8c593252ddad7dca08a0afc07896195fa73f2d6e"


def get(url, timeout=120, tries=5):
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        except Exception as e:  # network errors: wait and try again
            err = e
            time.sleep(3 + 3 * attempt)
    raise err


def save(path, data, sha):
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        print(f"  WARNING: checksum of {os.path.basename(path)} differs from the file used in the paper")
    with open(path, "wb") as f:
        f.write(data)


def done(path, sha):
    return os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == sha


def cmudict():
    out = os.path.join(RAW, "cmudict.dict")
    if not done(out, CMUDICT[1]):
        save(out, get(CMUDICT[0]), CMUDICT[1])
    print("cmudict ready")


def oasst():
    out = os.path.join(RAW, "oasst_ready.trees.jsonl.gz")
    if not done(out, OASST[1]):
        save(out, get(OASST[0], timeout=600), OASST[1])
    print("oasst ready")


def libri():
    """Transcripts only (no audio), read page by page from the dataset viewer."""
    out = os.path.join(RAW, "librispeech_test_clean.jsonl")
    if done(out, LIBRI_SHA):
        print("libri ready")
        return
    rows, off, total = [], 0, None
    while total is None or off < total:
        q = urllib.parse.urlencode({"dataset": "openslr/librispeech_asr", "config": "clean", "split": "test",
                                    "offset": off, "length": 100})
        d = json.loads(get("https://datasets-server.huggingface.co/rows?" + q, timeout=60))
        total = d["num_rows_total"]
        for r in d["rows"]:
            x = r["row"]
            rows.append({"id": x["id"], "speaker": x["speaker_id"], "chapter": x["chapter_id"], "text": x["text"]})
        off += 100
        time.sleep(0.3)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    save(out, data, LIBRI_SHA)
    print("libri ready,", len(rows), "utterances")


def pi():
    os.makedirs(os.path.join(RAW, "pi"), exist_ok=True)
    todo = [line.split() for line in open(os.path.join(ROOT, "data", "pi_files.txt")) if not line.startswith("#")]
    for n, (sha, _size, name) in enumerate(todo):
        out = os.path.join(RAW, "pi", name)
        if not done(out, sha):
            url = f"https://huggingface.co/datasets/{PI_REPO}/resolve/{PI_REV}/{urllib.parse.quote(name)}"
            save(out, get(url), sha)
        if (n + 1) % 50 == 0:
            print(f"  pi {n + 1}/{len(todo)}", flush=True)
    print("pi ready,", len(todo), "session files")


PARTS = {"cmudict": cmudict, "oasst": oasst, "libri": libri, "pi": pi}

if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    for part in sys.argv[1:] or list(PARTS):
        PARTS[part]()
