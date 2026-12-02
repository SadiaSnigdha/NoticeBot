import json

from domain_notice_extractor.agent_loop import (
    load_notice_corpus,
    run_agent,
)
from domain_notice_extractor.model_client import ModelResponse


class ScriptedClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = 0

    def generate(self, prompt, model, temperature, seed, max_tokens, schema=None):
        self.requests += 1
        return ModelResponse(
            text=json.dumps(next(self.replies)),
            prompt_tokens=10,
            completion_tokens=5,
        )


def test_agent_uses_notice_tools_and_writes_complete_jsonl_record(tmp_path):
    client = ScriptedClient(
        [
            {
                "type": "tool_call",
                "tool": "get_notice",
                "arguments": {"notice_id": "DN-042"},
                "call_id": "call-1",
            },
            {"type": "final", "answer": "The response deadline is 2026-06-15."},
        ]
    )
    path = tmp_path / "runs.jsonl"

    record = run_agent(
        "What is the deadline in DN-042?",
        client,
        task_id="deadline-dn-042",
        jsonl_path=path,
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
    )

    assert record["status"] == "completed"
    assert record["steps"] == client.requests == 2
    assert record["tool_calls"] == 1
    assert record["trace"][0]["observation"]["notice_id"] == "DN-042"
    assert record["trace"][0]["observation"]["text"].find("2026-06-15") >= 0
    assert record["tokens"] == {"input": 20, "output": 10}
    assert record["cost"] == 0.00004
    saved = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert saved == record


def test_missing_notice_is_a_structured_observation_and_agent_recovers(tmp_path):
    client = ScriptedClient(
        [
            {
                "type": "tool_call",
                "tool": "get_notice",
                "arguments": {"notice_id": "DN-999"},
            },
            {"type": "final", "answer": "That notice ID was not found."},
        ]
    )

    record = run_agent(
        "Find DN-999",
        client,
        task_id="missing-notice",
        jsonl_path=tmp_path / "runs.jsonl",
    )

    assert record["status"] == "completed"
    assert record["trace"][0]["observation"]["error"]["code"] == "notice_not_found"
    assert record["cost"] is None


def test_search_and_bounded_category_listing_use_the_bundled_corpus(tmp_path):
    corpus = load_notice_corpus()
    assert len(corpus) == 50
    client = ScriptedClient(
        [
            {
                "type": "tool_call",
                "tool": "search_notices",
                "arguments": {"query": "service outage DN-043"},
                "call_id": "search-1",
            },
            {
                "type": "tool_call",
                "tool": "list_notices",
                "arguments": {"limit": 2, "category": "safety"},
                "call_id": "list-1",
            },
            {"type": "final", "answer": "Found the matching notice and safety notices."},
        ]
    )

    record = run_agent(
        "Find the service outage DN-043 and list two safety notices.",
        client,
        task_id="search-and-list",
        jsonl_path=tmp_path / "runs.jsonl",
    )

    search_result = record["trace"][0]["observation"]
    assert search_result["count"] == 1
    assert search_result["matches"][0]["notice_id"] == "DN-043"
    list_result = record["trace"][1]["observation"]
    assert list_result["count"] == 2
    assert all("safety notice" in item["title"].casefold() for item in list_result["notices"])


def test_registered_tools_validate_arguments_before_dispatch(tmp_path):
    called = False

    def handler(_arguments):
        nonlocal called
        called = True
        return {}

    client = ScriptedClient(
        [
            {
                "type": "tool_call",
                "tool": "list_notices",
                "arguments": {"limit": 100, "unexpected": True},
            }
        ]
    )
    record = run_agent(
        "List notices",
        client,
        task_id="invalid-arguments",
        jsonl_path=tmp_path / "runs.jsonl",
        tool_handlers={"list_notices": handler},
    )

    assert record["status"] == "malformed_reply"
    assert not called

    malformed_tool_name = ScriptedClient(
        [{"type": "tool_call", "tool": ["get_notice"], "arguments": {}}]
    )
    malformed_record = run_agent(
        "Find a notice",
        malformed_tool_name,
        task_id="malformed-tool-name",
        jsonl_path=tmp_path / "malformed-tool.jsonl",
    )
    assert malformed_record["status"] == "malformed_reply"
