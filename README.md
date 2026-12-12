# Oracle-viseme decoding with a small language model

Code, test sets and outputs for the paper "Evaluating Large Language Models as Decoders for Visual Speech Recognition" (Rupok Adin, 2026, in preparation).

The study asks one question. If a lip reader saw every mouth shape (viseme) correctly, how many words would still be wrong because different words look the same on the lips? No video is used. The scripts start from text, compute the viseme sequence of every word, look up all words with the same sequence (the homophene set), and let a language model choose one word from each set.

![Overview of the experiment](paper/figures/fig_pipeline.png)

## Main result

Word error rate (WER) with the 13-class viseme mapping of Lee and Yook, known word boundaries and no training. The language model is Qwen2.5-0.5B (4-bit, MLX) used as a scorer with a beam search of width 24. Brackets give 95% bootstrap intervals.

| Test set (300 sentences each) | Unigram baseline | Language model | Language model + context |
|---|---|---|---|
| Book sentences (LibriSpeech test-clean) | 24.1 | 4.4 [3.6, 5.2] | 3.4 [2.7, 4.2] |
| Prompts to a chat assistant (OpenAssistant oasst1) | 21.5 | 2.6 [1.9, 3.4] | 1.5 [1.1, 2.0] |
| Prompts to a coding agent | 29.1 | 9.5 [8.1, 11.0] | 7.0 [5.8, 8.5] |

All other numbers of the paper (seven viseme mappings, word categories, viseme substitution noise, lexicon coverage, scoring against prompted selection) are in `results/summary.md` and `results/summary.json`.

## What is in this repository

| Path | Content |
|---|---|
| `lipceil.py` | Viseme mappings, pronunciations, text normalisation, lexicon and homophene index |
| `decode.py` | The decoder: unigram baseline and language model scoring with beam search |
| `decode_noisy.py` | Decoding under viseme substitution noise |
| `decode_ask_local.py`, `decode_claude.py`, `prompting.py` | Prompted selection with local Instruct models and with hosted Claude models |
| `analyze.py`, `summarize.py`, `stats.py` | WER, bootstrap intervals, tables, homophene statistics |
| `fetch_data.py`, `build_corpora.py` | Download of the source files and construction of the three test sets |
| `run_local.sh`, `run_api.sh` | Every run behind the tables of the paper |
| `paper/make_figures.py`, `paper/figures/` | Figures of the paper |
| `data/corpora/libri.jsonl`, `data/corpora/oasst.jsonl` | The book and chat test sets |
| `data/pi_files.txt` | The session files behind the coding test set, with checksums |
| `results/runs*/` | Reference and output of every sentence for the book and chat sets |

## The coding prompts are not included

The coding test set comes from the Hugging Face collection `MaxDevv/real-pi-coding-agent-traces-sessions`. Every session in that collection keeps the licence of its source dataset, and most sources state no licence. For that reason this repository does not contain the text of the coding prompts: neither the test set nor any output file of a run on it. The numbers for the coding set are in `results/summary.json`.

The set can be rebuilt exactly. `data/pi_files.txt` lists the 731 session files with their SHA-256 checksums, `fetch_data.py` downloads them from a fixed revision of the collection, and `build_corpora.py pi` selects the same 300 prompts (random seed 0). The rebuilt file `data/corpora/pi.jsonl` should have this SHA-256:

```
cc7fc5f7941fa2bf1017d78084cdd497723a032ea72e2fddc285e4d21d452023
```

## Requirements

- A Mac with Apple silicon. The language models run with MLX. The paper used an Apple M5 Pro.
- Python 3.15 and the packages in `requirements.txt`.
- The models are downloaded from Hugging Face by `mlx-lm` on first use: `mlx-community/Qwen2.5-0.5B-4bit` for the main results, and `Qwen2.5-3B-4bit`, `Qwen2.5-3B-Instruct-4bit` and `Qwen2.5-7B-Instruct-4bit` for the comparison of scoring and prompting.
- `g2p-en` downloads two small NLTK resources on first use.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## Reproducing the results

1. Download the source files into `data/raw` (about 340 MB, of which 303 MB are the coding sessions). The pronunciation dictionary is always needed. The other parts are needed only to rebuild the test sets.

```bash
python fetch_data.py
```

2. Build the test sets. The book and chat sets in this repository are the output of this step, so it is only required for the coding set.

```bash
python build_corpora.py libri oasst pi
```

3. Run the experiments. A run on 300 sentences with the 0.5B model takes between five and fifteen minutes. The prompted runs with constrained decoding take longer, up to about an hour each.

```bash
./run_local.sh
```

4. Optional: the two runs with hosted Claude models. This uses a paid API and needs `ANTHROPIC_API_KEY`. The argument is the most dollars one run may spend.

```bash
./run_api.sh 4
```

5. Compute the tables and draw the figures.

```bash
python summarize.py && python paper/make_figures.py
```

`summarize.py` writes only the rows for which it finds run files. Without the runs on the coding set it replaces `results/summary.json` with a file that has no coding rows. Use `git checkout results/` to restore the published numbers.

A single run looks like this:

```bash
python decode.py --corpus oasst --lm mlx-community/Qwen2.5-0.5B-4bit --map lee13 --beam 24 --context
```

## Determinism

- The test sets are drawn with `random.seed(0)`.
- Decoding is a beam search without sampling.
- The noise in `decode_noisy.py` is seeded per word from the sentence identifier, so every run sees the same corrupted visemes.
- Bootstrap intervals use 1,000 resamples with seed 0.
- The runs with hosted models are not deterministic.

## Licences and sources

- Code: MIT (see `LICENSE`).
- LibriSpeech (Panayotov et al., 2015): CC BY 4.0. `data/corpora/libri.jsonl` contains lowercase transcripts of test-clean.
- OpenAssistant oasst1: Apache 2.0. `data/corpora/oasst.jsonl` contains user messages and the assistant replies before them.
- CMU Pronouncing Dictionary: BSD 2-clause. It is downloaded, not included.
- Viseme mappings: Lee and Yook (2002) as printed in Fenghour et al. (2020), and Jeffers and Barley (1971) as printed in Cappelletta and Harte (2012). Two further mappings (22 and 8 classes) are our own.

## Citation

```
Rupok Adin. Evaluating Large Language Models as Decoders for Visual Speech Recognition. 2026. In preparation.
```
