from copy import deepcopy
import json

from domain_notice_extractor.agent_loop import run_agent
from domain_notice_extractor.model_client import ModelResponse


class ScriptedModel:
    def __init__(self, replies):
        self.replies = replies
        self.reply_index = 0
        self.requests = []

    def generate(self, prompt, model, temperature, seed, max_tokens, schema=None):
        self.requests.append(deepcopy(prompt))
        reply = self.replies[self.reply_index]
        self.reply_index += 1
        return ModelResponse(
            text=json.dumps(reply),
            prompt_tokens=10,
            completion_tokens=5,
        )

    def conversation_for_request(self, index):
        return json.loads(self.requests[index].split("CONVERSATION:\n", 1)[1])


def test_malformed_tool_request_does_not_run_handler(tmp_path):
    handler_calls = []
    model = ScriptedModel(
        [{"type": "tool_call", "tool": "get_notice", "arguments": {}}]
    )

    def lookup(arguments):
        handler_calls.append(arguments)
        return {"notice_id": "DN-042", "text": "Notice text"}

    record = run_agent(
        "Look up DN-042",
        model,
        task_id="assignment-2-malformed",
        jsonl_path=tmp_path / "runs.jsonl",
        tool_handlers={"get_notice": lookup},
    )

    assert record["status"] == "malformed_reply"
    assert record["steps"] == len(model.requests) == 1
    assert handler_calls == []


def test_timeout_and_retry_observations_are_forwarded_to_model(tmp_path):
    model = ScriptedModel(
        [
            {
                "type": "tool_call",
                "tool": "get_notice",
                "arguments": {"notice_id": "DN-042"},
            },
            {
                "type": "tool_call",
                "tool": "get_notice",
                "arguments": {"notice_id": "DN-042"},
            },
            {"type": "final", "answer": "The deadline is 2026-06-15."},
        ]
    )
    executions = []

    def lookup(arguments):
        executions.append(deepcopy(arguments))
        if len(executions) == 1:
            raise TimeoutError("Lookup timed out.")
        return {"notice_id": "DN-042", "text": "Response deadline: 2026-06-15."}

    record = run_agent(
        "What is the deadline in DN-042?",
        model,
        task_id="assignment-2-timeout-retry",
        jsonl_path=tmp_path / "runs.jsonl",
        tool_handlers={"get_notice": lookup},
    )

    assert record["status"] == "completed"
    assert record["steps"] == len(model.requests) == 3
    assert record["tool_calls"] == 2
    assert executions == [
        {"notice_id": "DN-042"},
        {"notice_id": "DN-042"},
    ]
    timeout_observation = model.conversation_for_request(1)[-1]
    assert timeout_observation["content"] == {
        "error": {"code": "timeout", "message": "Lookup timed out."}
    }
    successful_observation = model.conversation_for_request(2)[-1]
    assert successful_observation["content"] == {
        "notice_id": "DN-042",
        "text": "Response deadline: 2026-06-15.",
    }


def test_step_cap_leaves_final_reply_unused(tmp_path):
    model = ScriptedModel(
        [
            {
                "type": "tool_call",
                "tool": "get_notice",
                "arguments": {"notice_id": "DN-042"},
            },
            {
                "type": "tool_call",
                "tool": "get_notice",
                "arguments": {"notice_id": "DN-043"},
            },
            {"type": "final", "answer": "This reply must remain unused."},
        ]
    )

    record = run_agent(
        "Look up two notices",
        model,
        task_id="assignment-2-step-cap",
        jsonl_path=tmp_path / "runs.jsonl",
        max_steps=2,
    )

    assert record["status"] == "step_limit"
    assert record["steps"] == len(model.requests) == 2
    assert model.reply_index == 2
    assert record["tool_calls"] == 2
