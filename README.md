# Domain Notice Extraction Experiment

This project compares prompt-only JSON extraction with Ollama grammar-constrained extraction across 50 regulatory-style domain notices.

## Setup

```powershell
py -m pip install -e ".[test]"
ollama pull qwen2.5:7b
py build_corpus.py
```

## Run

Start Ollama, then run the 300 model calls:

```powershell
py main.py --model qwen2.5:7b --temperature 0 --seed 42 --max-tokens 512 --runs 3
```

Add notional pricing with `--input-cost` and `--output-cost` (USD per million tokens). The ledger records every call, including prompt/completion token counts and cost.

Use `--timeout` to change the per-request timeout (300 seconds by default) and `--retries` to set Ollama connection retries (3 by default). The CLI prints progress for every notice and safely saves the completed ledger entries when interrupted.

Configuration, method summaries, spread, raw model outputs, validation results, and ledger files are written to `results/`.

## Outputs

- `data/corpus.json`: 50 notices.
- `data/answer_key.json`: manually authored expected values.
- `schemas/notice_v1.json`: versioned JSON Schema v1.
- `results/report.json`: invalid rates, field accuracy, and spread.
- `results/ledger.csv` and `results/ledger.json`: per-call evidence and totals.
- `results/raw/`: raw model response for each notice and run.

Keep model, temperature, seed, and token limit unchanged between methods. Ollama receives the same prompt and uses `format=schema` only for the grammar-constrained method.

## Tests

```powershell
py -m pytest
```
