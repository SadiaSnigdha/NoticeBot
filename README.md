# NoticeBot

## Setup

Use Python 3.10 or later. From the repository folder, install the project and test dependencies:

```powershell
python -m pip install -e ".[test]"
```

Install and start Ollama, then ensure the evaluation model is available:

```powershell
ollama pull qwen2.5:3b
```

## Tests

Run the Assignment 2 scripted-model tests without network access or model weights:

```powershell
python -m pytest -v tests/test_assignment2.py
```

Run the full test suite:

```powershell
python -m pytest -q
```

## Local-model evaluation (Assignment 3)

Run all 20 answer-key-graded tasks three times each (60 attempts) with one command:

```powershell
python -m domain_notice_extractor.evaluation --model qwen2.5:3b
```

The evaluator starts a fresh conversation and corpus fixture for each trial. Each trial
gets a unique run ID. Expected values are loaded from `data/answer_key.json` for grading
and are not included in the model prompt. The command creates a unique output folder
under `results/evaluations/` containing:

- `run_records.jsonl`: one record per trial, including prompt, fixture, expected result,
  grader verdict/reason, agent trace, timing, tokens, and cost when configured.
- `summary.json` and `summary.md`: pass@3, pass^3, per-trial pass rate, common failure
  reasons, median and p95 elapsed time, token totals, and cost availability.

The summary records the model, settings, task IDs, and SHA-256 hashes of the corpus and
answer key. Cost is `null` unless both per-million token rates are provided. To report
cost, pass both rate flags, for example:

```powershell
python -m domain_notice_extractor.evaluation --model qwen2.5:3b --input-cost-per-million 0.0 --output-cost-per-million 0.0
```

Adjust Ollama connection and generation settings with `--base-url`, `--timeout`,
`--temperature`, `--seed`, `--max-tokens`, and `--max-steps`. Use `--help` for all options.
