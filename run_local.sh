#!/bin/bash
# Every local run behind the tables of the paper, in the order of the tables.
# Results land in results/runs, results/runs_api and results/runs_noisy. Decoding is deterministic.
# Usage: ./run_local.sh            (PY=path/to/python ./run_local.sh to pick the interpreter)
cd "$(dirname "$0")"
PY=${PY:-python}
S=mlx-community/Qwen2.5-0.5B-4bit
M=mlx-community/Qwen2.5-3B-4bit
ALL="libri oasst pi"
run() { echo "### $*"; $PY "$@" 2>&1 | grep -v nltk_data | tail -1; }

# unigram baseline, every mapping, 300 sentences
for c in $ALL; do
  for m in phoneme39 fine22 lee13 lee12 jeffers12 jeffers11 coarse8; do run decode.py --corpus $c --map $m; done
done
# main result: 13 and 12 classes, without and with context, 300 sentences
for c in $ALL; do
  for m in lee13 lee12; do
    run decode.py --corpus $c --lm $S --map $m --beam 24
    run decode.py --corpus $c --lm $S --map $m --beam 24 --context
  done
done
# the other mappings, first 150 sentences
for c in $ALL; do
  for m in phoneme39 fine22 jeffers12 jeffers11 coarse8; do run decode.py --corpus $c --lm $S --map $m --n 150 --beam 24; done
done
# lexicon without the words of the test set
for c in oasst pi; do
  run decode.py --corpus $c --map lee12 --lexicon general
  run decode.py --corpus $c --lm $S --map lee12 --n 150 --beam 24 --lexicon general
done
# scoring with the 3B model, and prompted selection with local Instruct models, first 100 sentences
for c in oasst pi; do
  run decode.py --corpus $c --lm $M --map lee12 --n 100 --beam 24
  for size in 3B 7B; do
    run decode_ask_local.py --corpus $c --n 100 --model mlx-community/Qwen2.5-$size-Instruct-4bit
    run decode_ask_local.py --corpus $c --n 100 --model mlx-community/Qwen2.5-$size-Instruct-4bit --forced
  done
done
# viseme substitution noise, first 100 sentences
for c in oasst pi; do
  for p in 0.05 0.1 0.2; do
    run decode_noisy.py --corpus $c --lm $S --noise $p --n 100 --extra 30
    run decode_noisy.py --corpus $c --lm $S --noise $p --n 100 --extra 30 --context
  done
done
echo "### DONE"
