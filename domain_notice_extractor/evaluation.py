"""Run and grade the 20-task local-model evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import uuid
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .agent_loop import AgentClient, load_notice_corpus, run_agent
from .evaluation_tasks import build_evaluation_tasks
from .model_client import OllamaClient


ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "corpus.json"
ANSWER_KEY_PATH = ROOT / "data" / "answer_key.json"
PROMPT_VERSION = "notice-agent-eval-v1"
TRIALS_PER_TASK = 3


def load_answer_key(path: Path = ANSWER_KEY_PATH) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected an answer-key object in {path}")
    return data


def grade_answer(
    status: str,
    final_answer: str | None,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    if status != "completed":
        return {"verdict": "fail", "reason": f"terminal_status:{status}"}
    if not isinstance(final_answer, str) or not final_answer.strip():
        return {"verdict": "fail", "reason": "missing_final_answer"}
    try:
        actual = json.loads(final_answer)
    except json.JSONDecodeError:
        return {"verdict": "fail", "reason": "invalid_json_answer"}
    if not isinstance(actual, dict):
        return {"verdict": "fail", "reason": "answer_is_not_an_object"}
    mismatches = [
        key
        for key, expected_value in expected.items()
        if key not in actual or actual[key] != expected_value
    ]
    if mismatches:
        return {
            "verdict": "fail",
            "reason": "field_mismatch:" + ",".join(mismatches),
        }
    return {"verdict": "pass", "reason": "all_required_fields_match"}


def _percentile_95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return round(ordered[rank - 1], 3)


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    results_by_task: dict[str, list[bool]] = defaultdict(list)
    failure_reasons: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    elapsed = []
    costs = []
    token_inputs = []
    token_outputs = []

    for record in records:
        evaluation = record["evaluation"]
        grader = evaluation["grader"]
        passed = grader["verdict"] == "pass"
        results_by_task[record["task_id"]].append(passed)
        status_counts[record["status"]] += 1
        if not passed:
            failure_reasons[grader["reason"]] += 1
        if isinstance(record.get("wall_clock_ms"), (int, float)):
            elapsed.append(float(record["wall_clock_ms"]))
        if isinstance(record.get("cost"), (int, float)):
            costs.append(float(record["cost"]))
        tokens = record.get("tokens", {})
        if isinstance(tokens.get("input"), int):
            token_inputs.append(tokens["input"])
        if isinstance(tokens.get("output"), int):
            token_outputs.append(tokens["output"])

    task_pass_counts = [
        sum(outcomes)
        for outcomes in results_by_task.values()
    ]
    task_count = len(results_by_task)
    trial_count = len(records)
    successful_trials = sum(task_pass_counts)
    all_costs_available = len(costs) == trial_count and trial_count > 0
    return {
        "tasks": task_count,
        "trials": trial_count,
        "metrics": {
            "pass@3": (
                sum(count > 0 for count in task_pass_counts) / task_count
                if task_count
                else 0.0
            ),
            "pass^3": (
                sum(count == TRIALS_PER_TASK for count in task_pass_counts) / task_count
                if task_count
                else 0.0
            ),
            "per_trial_pass_rate": (
                successful_trials / trial_count if trial_count else 0.0
            ),
        },
        "successful_trials": successful_trials,
        "status_counts": dict(sorted(status_counts.items())),
        "common_failure_reasons": [
            {"reason": reason, "count": count}
            for reason, count in failure_reasons.most_common(10)
        ],
        "wall_clock_ms": {
            "median": round(statistics.median(elapsed), 3) if elapsed else None,
            "p95": _percentile_95(elapsed),
        },
        "tokens": {
            "input": sum(token_inputs) if len(token_inputs) == trial_count else None,
            "output": sum(token_outputs) if len(token_outputs) == trial_count else None,
        },
        "cost_usd": {
            "total": round(sum(costs), 10) if all_costs_available else None,
            "available_trials": len(costs),
        },
        "cost_reporting_policy": (
            "Total cost is null unless all attempts have cost data. Per-attempt cost "
            "is null unless both configured per-million rates and both token counts "
            "are available; when priced, the Class 1 ledger formula is used."
        ),
    }


def _write_summary_markdown(
    path: Path,
    summary: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    metrics = summary["metrics"]
    timing = summary["wall_clock_ms"]
    cost = summary["cost_usd"]["total"]
    lines = [
        "# Local notice-agent evaluation",
        "",
        f"- Model: `{metadata['model']}`",
        f"- Corpus SHA-256: `{metadata['corpus_sha256']}`",
        f"- Answer-key SHA-256: `{metadata['answer_key_sha256']}`",
        f"- Tasks / trials: {summary['tasks']} / {summary['trials']}",
        f"- pass@3: {metrics['pass@3']:.3f}",
        f"- pass^3: {metrics['pass^3']:.3f}",
        f"- Per-trial pass rate: {metrics['per_trial_pass_rate']:.3f}",
        f"- Median elapsed time: {timing['median']} ms",
        f"- p95 elapsed time: {timing['p95']} ms",
        f"- Total cost: {cost if cost is not None else 'unavailable'} USD",
        "",
        "## Common failure reasons",
        "",
    ]
    failures = summary["common_failure_reasons"]
    if failures:
        lines.extend(f"- `{item['reason']}`: {item['count']}" for item in failures)
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "Run records, including each task prompt, fixture, expected result, grader verdict, "
            "trace, and run ID, are in `run_records.jsonl`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(
    client: AgentClient,
    *,
    model: str,
    corpus: Sequence[Mapping[str, str]],
    answer_key: Mapping[str, Mapping[str, Any]],
    corpus_sha256: str,
    answer_key_sha256: str,
    output_base: Path,
    temperature: float = 0.1,
    seed: int = 42,
    max_tokens: int = 256,
    max_steps: int = 5,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    corpus_path: Path = CORPUS_PATH,
    answer_key_path: Path = ANSWER_KEY_PATH,
) -> dict[str, Any]:
    tasks = build_evaluation_tasks(corpus, answer_key)
    evaluation_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    output_dir = output_base / evaluation_id
    output_dir.mkdir(parents=True, exist_ok=False)
    records_path = output_dir / "run_records.jsonl"
    records: list[dict[str, Any]] = []

    metadata = {
        "evaluation_id": evaluation_id,
        "model": model,
        "corpus_version": "Class 2 50-notice corpus",
        "prompt_version": PROMPT_VERSION,
        "temperature": temperature,
        "base_seed": seed,
        "seed_policy": "base seed plus trial index minus one",
        "max_tokens": max_tokens,
        "max_steps": max_steps,
        "trials_per_task": TRIALS_PER_TASK,
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_sha256,
        "answer_key_path": str(answer_key_path),
        "answer_key_sha256": answer_key_sha256,
        "input_cost_per_million_usd": input_cost_per_million,
        "output_cost_per_million_usd": output_cost_per_million,
        "task_ids": [task.task_id for task in tasks],
    }

    for task in tasks:
        for trial in range(1, TRIALS_PER_TASK + 1):
            fixture = deepcopy(task.fixture)
            prompt = task.prompt()
            annotated: dict[str, dict[str, Any]] = {}

            def annotate(record: dict[str, Any]) -> None:
                record["evaluation"] = {
                    "trial": trial,
                    "prompt_version": PROMPT_VERSION,
                    "prompt": prompt,
                    "fixture": deepcopy(fixture),
                    "success_criteria": task.success_criteria,
                    "expected_result": deepcopy(task.expected),
                    "grader": grade_answer(
                        record["status"],
                        record.get("final_answer"),
                        task.expected,
                    ),
                }
                annotated["record"] = record

            try:
                run_agent(
                    prompt,
                    client,
                    task_id=task.task_id,
                    jsonl_path=records_path,
                    record_annotator=annotate,
                    corpus=deepcopy(list(corpus)),
                    model=model,
                    temperature=temperature,
                    seed=seed + trial - 1,
                    max_tokens=max_tokens,
                    max_steps=max_steps,
                    input_cost_per_million=input_cost_per_million,
                    output_cost_per_million=output_cost_per_million,
                )
            except RuntimeError:
                if "record" not in annotated:
                    raise
            record = annotated.get("record")
            if record is None:
                raise RuntimeError(
                    f"Agent produced no run record for {task.task_id} trial {trial}"
                )
            records.append(record)

    if len(records) != len(tasks) * TRIALS_PER_TASK:
        raise RuntimeError("Evaluation did not produce exactly 60 trial records")

    summary = summarize_records(records)
    summary.update(metadata)
    summary["output_files"] = {
        "run_records_jsonl": str(records_path),
        "summary_json": str(output_dir / "summary.json"),
        "summary_markdown": str(output_dir / "summary.md"),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_summary_markdown(output_dir / "summary.md", summary, metadata)
    return summary


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 20 notice-agent tasks three times each against local Ollama."
    )
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--input-cost-per-million", type=float)
    parser.add_argument("--output-cost-per-million", type=float)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "evaluations",
    )
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--answer-key", type=Path, default=ANSWER_KEY_PATH)
    args = parser.parse_args(argv)

    if (args.input_cost_per_million is None) != (
        args.output_cost_per_million is None
    ):
        parser.error("provide both input and output cost rates, or neither")

    corpus = load_notice_corpus(args.corpus)
    answer_key = load_answer_key(args.answer_key)
    client = OllamaClient(
        base_url=args.base_url,
        timeout=args.timeout,
        retries=args.retries,
    )
    summary = run_evaluation(
        client,
        model=args.model,
        corpus=corpus,
        answer_key=answer_key,
        corpus_sha256=_sha256(args.corpus),
        answer_key_sha256=_sha256(args.answer_key),
        output_base=args.output_dir,
        temperature=args.temperature,
        seed=args.seed,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
        input_cost_per_million=args.input_cost_per_million,
        output_cost_per_million=args.output_cost_per_million,
        corpus_path=args.corpus,
        answer_key_path=args.answer_key,
    )
    print(
        f"Finished {summary['trials']} attempts; "
        f"pass@3={summary['metrics']['pass@3']:.3f}, "
        f"pass^3={summary['metrics']['pass^3']:.3f}, "
        f"per-trial pass rate={summary['metrics']['per_trial_pass_rate']:.3f}"
    )
    print(f"Results: {summary['output_files']['summary_markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
