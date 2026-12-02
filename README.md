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

## Assignment 1: run the three-tool agent

Run the scripted loop tests without network access or model weights:

```powershell
python -m pytest -v tests/test_agent_loop.py
```

To run one question against the local Ollama model, first start Ollama and pull the
model as described in Setup, then run:

```powershell
python -c "from pathlib import Path; from domain_notice_extractor.agent_loop import run_agent; from domain_notice_extractor.model_client import OllamaClient; print(run_agent('What is the response deadline in DN-042?', OllamaClient(), task_id='manual-dn-042', jsonl_path=Path(r'results\assignment1.jsonl'), model='qwen2.5:3b'))"
```

The attempt record is appended to `results/assignment1.jsonl`. Change the question,
`task_id`, or model as needed; use a new `task_id` for a different task.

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
