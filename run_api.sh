#!/bin/bash
# Prompted selection with hosted Claude models on the 300 coding prompts (paid API).
# Needs ANTHROPIC_API_KEY in the environment or in a .env file in this folder.
# Usage: ./run_api.sh CAP     CAP is the most dollars one run may spend, for example 4
# In the paper the Sonnet run cost 2.48 dollars and the Haiku run 0.19 dollars.
cd "$(dirname "$0")"
PY=${PY:-python}
CAP=${1:?give a dollar cap per run, for example: ./run_api.sh 4}
$PY decode_claude.py --corpus pi --model claude-sonnet-5-5 --effort high --n 300 --workers 6 --max_cost "$CAP" 2>&1 | tail -1
$PY decode_claude.py --corpus pi --model claude-haiku-5-5 --n 300 --workers 6 --max_cost "$CAP" 2>&1 | tail -1
