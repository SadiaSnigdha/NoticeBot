import json
from typing import Any, Iterable

from .schema import validate


def parse_json(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        return None, [f"JSON parse error: {error.msg}"]
    if not isinstance(value, dict):
        return None, ["JSON root must be an object"]
    errors = validate(value)
    if errors:
        return value, errors
    return value, []


def field_accuracy(predicted: dict[str, Any] | None, answer: dict[str, Any],
                  fields: Iterable[str]) -> float:
    if predicted is None:
        return 0.0
    fields = list(fields)
    if not fields:
        return 1.0
    correct = sum(predicted.get(field) == answer.get(field) for field in fields)
    return correct / len(fields)


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        return {"invalid_rate": 1.0, "field_accuracy": 0.0}
    invalid = sum(not result["valid"] for result in results)
    accuracy = sum(result["field_accuracy"] for result in results) / len(results)
    return {
        "invalid_rate": invalid / len(results),
        "field_accuracy": accuracy,
    }
