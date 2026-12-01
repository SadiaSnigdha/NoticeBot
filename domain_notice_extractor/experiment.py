import json
from pathlib import Path
from typing import Any, Protocol

from .ledger import Ledger
from .model_client import ModelResponse
from .schema import load_schema
from .scoring import field_accuracy, parse_json


class Client(Protocol):
    def generate(self, prompt: str, model: str, temperature: float, seed: int,
                 max_tokens: int, schema: dict[str, Any] | None = None) -> ModelResponse: ...


def build_prompt(notice_text: str) -> str:
    return (
        "Extract structured fields from the domain notice below. "
        "Return only a valid JSON object. Preserve exact text for string fields. "
        "Use null for a missing nullable field.\n\n"
        f"NOTICE:\n{notice_text}"
    )


def run_experiment(
    corpus: list[dict[str, Any]],
    answer_key: dict[str, dict[str, Any]],
    client: Client,
    ledger: Ledger,
    model: str,
    temperature: float,
    seed: int,
    max_tokens: int,
    runs: int,
    output_dir: Path,
) -> dict[str, Any]:
    schema = load_schema()
    fields = [
        "schema_version",
        "notice_id",
        "notice_type",
        "organization",
        "jurisdiction",
        "effective_date",
        "deadline",
        "action_required",
        "penalty_amount",
        "currency",
        "contact_email",
    ]
    report: dict[str, Any] = {
        "configuration": {
            "model": model,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "runs": runs,
        },
        "methods": {},
    }

    for method in ("prompt_only", "grammar_constrained"):
        run_summaries: list[dict[str, float]] = []
        raw_dir = output_dir / "raw" / method
        raw_dir.mkdir(parents=True, exist_ok=True)

        for run in range(1, runs + 1):
            print(f"Starting {method}, run {run}/{runs}", flush=True)
            scored: list[dict[str, Any]] = []
            for notice_index, notice in enumerate(corpus, start=1):
                print(
                    f"[{method} run {run}/{runs}] "
                    f"{notice['notice_id']} ({notice_index}/{len(corpus)})",
                    flush=True,
                )
                prompt = build_prompt(notice["text"])
                response_schema = schema if method == "grammar_constrained" else None
                response = client.generate(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    seed=seed,
                    max_tokens=max_tokens,
                    schema=response_schema,
                )
                ledger.record(
                    method=method,
                    run=run,
                    notice_id=notice["notice_id"],
                    model=model,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                )

                predicted, errors = parse_json(response.text)
                raw_path = raw_dir / f"run_{run}_{notice['notice_id']}.json"
                raw_path.write_text(response.text, encoding="utf-8")
                scored.append({
                    "notice_id": notice["notice_id"],
                    "valid": not errors,
                    "validation_errors": errors,
                    "field_accuracy": field_accuracy(
                        predicted, answer_key[notice["notice_id"]], fields
                    ),
                })

            invalid = sum(not item["valid"] for item in scored)
            accuracy = sum(item["field_accuracy"] for item in scored) / len(scored)
            summary = {
                "invalid_rate": invalid / len(scored),
                "field_accuracy": accuracy,
            }
            run_summaries.append(summary)
            (output_dir / f"{method}_run_{run}.json").write_text(
                json.dumps(scored, indent=2), encoding="utf-8"
            )

        accuracies = [item["field_accuracy"] for item in run_summaries]
        invalid_rates = [item["invalid_rate"] for item in run_summaries]
        report["methods"][method] = {
            "runs": run_summaries,
            "spread": {
                "invalid_rate": max(invalid_rates) - min(invalid_rates),
                "field_accuracy": max(accuracies) - min(accuracies),
            },
        }

    report["ledger_totals"] = ledger.totals()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    ledger.save()
    return report
