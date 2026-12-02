"""A bounded three-tool agent over the bundled 50-notice corpus.

Tool contracts:
* search_notices(query: str) -> {"matches": [{"notice_id": str, "title": str}], "count": int}
* get_notice(notice_id: str) -> {"notice_id": str, "text": str} or
  {"notice_id": str, "error": {"code": str, "message": str}}
* list_notices(limit: int, category?: str) -> {"notices": [...], "count": int,
  "limit": int, "category": str | null}

Each tool takes a JSON object with exactly its documented fields; required fields
are query, notice_id, and limit respectively. Categories are inferred from the
corpus notice text because the source data has no separate category field.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from .model_client import ModelResponse


class AgentClient(Protocol):
    def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        seed: int,
        max_tokens: int,
        schema: dict[str, Any] | None = None,
    ) -> ModelResponse: ...


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_PATH = ROOT / "data" / "corpus.json"

TOOL_CONTRACTS: dict[str, dict[str, Any]] = {
    "search_notices": {
        "description": "Find notices whose text contains all query terms.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "returns": {
            "matches": [{"notice_id": "string", "title": "string"}],
            "count": "integer",
        },
    },
    "get_notice": {
        "description": "Return the full text for one notice ID.",
        "parameters": {
            "type": "object",
            "properties": {"notice_id": {"type": "string", "minLength": 1}},
            "required": ["notice_id"],
            "additionalProperties": False,
        },
        "returns": {
            "notice_id": "string",
            "text": "string",
            "error": {"code": "string", "message": "string"},
        },
    },
    "list_notices": {
        "description": "List up to 50 notices, optionally filtered by category.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "category": {"type": "string", "minLength": 1},
            },
            "required": ["limit"],
            "additionalProperties": False,
        },
        "returns": {
            "notices": [{"notice_id": "string", "title": "string"}],
            "count": "integer",
            "limit": "integer",
            "category": "string or null",
        },
    },
}

RESPONSE_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "type": {"const": "tool_call"},
                "tool": {"type": "string", "enum": list(TOOL_CONTRACTS)},
                "arguments": {"type": "object"},
                "call_id": {"type": "string"},
            },
            "required": ["type", "tool", "arguments"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "type": {"const": "final"},
                "answer": {"type": "string", "minLength": 1},
            },
            "required": ["type", "answer"],
            "additionalProperties": False,
        },
    ]
}


class ToolExecutionError(Exception):
    """An expected tool failure that can be returned as an observation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def load_notice_corpus(path: Path = DEFAULT_CORPUS_PATH) -> list[dict[str, str]]:
    """Load and validate the bundled Class 2 notice corpus."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 50:
        raise ValueError(f"Expected 50 notices in {path}")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("notice_id"), str)
        or not isinstance(item.get("text"), str)
        for item in data
    ):
        raise ValueError(f"Invalid notice record in {path}")
    return data


def _title(notice: Mapping[str, str]) -> str:
    return notice["text"].split(". ", 1)[0].rstrip(".")


def _category(notice: Mapping[str, str]) -> str | None:
    match = re.search(r"\bis a (.+?) notice issued by\b", notice["text"], re.IGNORECASE)
    return match.group(1).casefold() if match else None


def _make_tools(
    corpus: Sequence[Mapping[str, str]],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    by_id = {notice["notice_id"]: notice for notice in corpus}

    def search_notices(arguments: dict[str, Any]) -> dict[str, Any]:
        query_terms = re.findall(r"[\w-]+", arguments["query"].casefold())
        matches = [
            {"notice_id": notice["notice_id"], "title": _title(notice)}
            for notice in corpus
            if all(
                term in f"{notice['notice_id']} {notice['text']}".casefold()
                for term in query_terms
            )
        ]
        return {"matches": matches, "count": len(matches)}

    def get_notice(arguments: dict[str, Any]) -> dict[str, Any]:
        notice_id = arguments["notice_id"]
        notice = by_id.get(notice_id)
        if notice is None:
            return {
                "notice_id": notice_id,
                "error": {
                    "code": "notice_not_found",
                    "message": f"No notice found with ID '{notice_id}'.",
                },
            }
        return {"notice_id": notice_id, "text": notice["text"]}

    def list_notices(arguments: dict[str, Any]) -> dict[str, Any]:
        limit = arguments["limit"]
        category = arguments.get("category")
        selected = [
            notice
            for notice in corpus
            if category is None
            or (_category(notice) or "").casefold() == category.casefold()
        ][:limit]
        return {
            "notices": [
                {"notice_id": notice["notice_id"], "title": _title(notice)}
                for notice in selected
            ],
            "count": len(selected),
            "limit": limit,
            "category": category,
        }

    return {
        "search_notices": search_notices,
        "get_notice": get_notice,
        "list_notices": list_notices,
    }


def _valid_arguments(tool_name: str, arguments: Any) -> bool:
    if not isinstance(arguments, dict):
        return False
    expected_fields = {
        "search_notices": {"query"},
        "get_notice": {"notice_id"},
        "list_notices": {"limit", "category"},
    }[tool_name]
    required_fields = {
        "search_notices": {"query"},
        "get_notice": {"notice_id"},
        "list_notices": {"limit"},
    }[tool_name]
    if not required_fields.issubset(arguments) or not set(arguments).issubset(expected_fields):
        return False
    if tool_name == "search_notices":
        return isinstance(arguments["query"], str) and bool(arguments["query"].strip())
    if tool_name == "get_notice":
        return isinstance(arguments["notice_id"], str) and bool(arguments["notice_id"].strip())
    limit = arguments["limit"]
    category = arguments.get("category")
    return (
        isinstance(limit, int)
        and not isinstance(limit, bool)
        and 1 <= limit <= 50
        and (
            "category" not in arguments
            or (isinstance(category, str) and bool(category.strip()))
        )
    )


def _parse_reply(text: Any) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(reply, dict):
        return None
    if reply.get("type") == "final":
        if set(reply) == {"type", "answer"} and isinstance(reply["answer"], str):
            if reply["answer"].strip():
                return reply
        return None
    if reply.get("type") == "tool_call":
        valid_keys = {"type", "tool", "arguments", "call_id"}
        if not set(reply).issubset(valid_keys) or not {"type", "tool", "arguments"}.issubset(reply):
            return None
        if not isinstance(reply["tool"], str) or reply["tool"] not in TOOL_CONTRACTS:
            return None
        if not _valid_arguments(reply["tool"], reply["arguments"]):
            return None
        if "call_id" in reply and (
            not isinstance(reply["call_id"], str) or not reply["call_id"].strip()
        ):
            return None
        return reply
    return None


def _build_prompt(question: str, conversation: list[dict[str, Any]]) -> str:
    tools = [
        {"name": name, **contract}
        for name, contract in TOOL_CONTRACTS.items()
    ]
    return (
        "You are an assistant answering questions about the notice corpus. "
        "Use only the registered tools when you need corpus facts. Respond with "
        'one JSON object: {"type":"tool_call","tool":"...","arguments":{...},'
        '"call_id":"optional"} or {"type":"final","answer":"..."}. '
        "A tool observation may contain a structured error; recover if possible. "
        "Do not invent notice facts.\n"
        f"TOOLS:\n{json.dumps(tools, ensure_ascii=False)}\n"
        f"QUESTION:\n{question}\n"
        f"CONVERSATION:\n{json.dumps(conversation, ensure_ascii=False)}"
    )


def _write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def run_agent(
    question: str,
    client: AgentClient,
    *,
    task_id: str,
    jsonl_path: Path,
    record_annotator: Callable[[dict[str, Any]], None] | None = None,
    corpus: Sequence[Mapping[str, str]] | None = None,
    model: str = "qwen2.5:7b",
    temperature: float = 0.0,
    seed: int = 42,
    max_tokens: int = 512,
    max_steps: int = 8,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    tool_handlers: Mapping[
        str, Callable[[dict[str, Any]], dict[str, Any]]
    ] | None = None,
) -> dict[str, Any]:
    """Run one attempt and append its terminal record to JSONL.

    The client must implement the existing ``generate(prompt, model,
    temperature, seed, max_tokens, schema)`` interface. Unknown pricing or
    token usage is reported as null; when available, cost uses the Class 1
    ledger formula (tokens multiplied by per-million rates, divided by 1e6).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    for rate in (input_cost_per_million, output_cost_per_million):
        if rate is not None and (
            not isinstance(rate, (int, float))
            or isinstance(rate, bool)
            or not math.isfinite(rate)
            or rate < 0
        ):
            raise ValueError("cost rates must be finite non-negative numbers")

    notices = list(corpus) if corpus is not None else load_notice_corpus()
    handlers = _make_tools(notices)
    if tool_handlers:
        if not set(tool_handlers).issubset(TOOL_CONTRACTS):
            raise ValueError("tool_handlers may only override registered tools")
        handlers.update(tool_handlers)

    run_id = str(uuid.uuid4())
    started = time.monotonic()
    conversation: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    input_counts: list[int | None] = []
    output_counts: list[int | None] = []
    final_answer: str | None = None
    status = "step_limit"
    steps = 0
    tool_calls = 0
    model_error: RuntimeError | None = None

    def finish() -> dict[str, Any]:
        input_total = (
            sum(input_counts)
            if input_counts and all(value is not None for value in input_counts)
            else None
        )
        output_total = (
            sum(output_counts)
            if output_counts and all(value is not None for value in output_counts)
            else None
        )
        cost: float | None = None
        if (
            input_cost_per_million is not None
            and output_cost_per_million is not None
            and input_total is not None
            and output_total is not None
        ):
            cost = round(
                (
                    input_total * input_cost_per_million
                    + output_total * output_cost_per_million
                )
                / 1_000_000,
                10,
            )
        record = {
            "task_id": task_id,
            "run_id": run_id,
            "status": status,
            "final_answer": final_answer,
            "steps": steps,
            "tool_calls": tool_calls,
            "tokens": {"input": input_total, "output": output_total},
            "cost": cost,
            "cost_currency": "USD" if cost is not None else None,
            "reporting_policy": (
                "Token totals are null if any model response omits that token count. "
                "Cost is null unless both per-million rates and both token totals "
                "are available; otherwise cost follows the Class 1 ledger formula."
            ),
            "wall_clock_ms": round((time.monotonic() - started) * 1000, 3),
            "trace": trace,
        }
        if record_annotator is not None:
            record_annotator(record)
        _write_record(jsonl_path, record)
        return record

    for step in range(1, max_steps + 1):
        steps += 1
        entry: dict[str, Any] = {"step": step}
        trace.append(entry)
        try:
            response: ModelResponse = client.generate(
                prompt=_build_prompt(question, conversation),
                model=model,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                schema=RESPONSE_SCHEMA,
            )
        except RuntimeError as exc:
            entry["request_error"] = str(exc)
            status = "model_error"
            model_error = exc
            break
        input_token_count = getattr(response, "prompt_tokens", None)
        output_token_count = getattr(response, "completion_tokens", None)
        input_counts.append(
            input_token_count
            if isinstance(input_token_count, int)
            and not isinstance(input_token_count, bool)
            and input_token_count >= 0
            else None
        )
        output_counts.append(
            output_token_count
            if isinstance(output_token_count, int)
            and not isinstance(output_token_count, bool)
            and output_token_count >= 0
            else None
        )

        reply = _parse_reply(getattr(response, "text", None))
        if reply is None:
            entry["model_reply"] = getattr(response, "text", None)
            status = "malformed_reply"
            break

        entry["model_reply"] = reply
        conversation.append({"role": "assistant", "content": reply})
        if reply["type"] == "final":
            final_answer = reply["answer"]
            status = "completed"
            break

        tool_calls += 1
        name = reply["tool"]
        call_id = reply.get("call_id")
        try:
            observation = handlers[name](reply["arguments"])
        except ToolExecutionError as exc:
            observation = {
                "error": {"code": exc.code, "message": str(exc)}
            }
        except TimeoutError as exc:
            observation = {
                "error": {"code": "timeout", "message": str(exc)}
            }
        entry["tool_call"] = {
            "tool": name,
            "arguments": reply["arguments"],
            "call_id": call_id,
        }
        entry["observation"] = observation
        conversation.append(
            {
                "role": "tool",
                "name": name,
                "call_id": call_id,
                "content": observation,
            }
        )

    record = finish()
    if model_error is not None:
        raise model_error
    return record
