import json

from domain_notice_extractor.agent_loop import load_notice_corpus
from domain_notice_extractor.evaluation import (
    grade_answer,
    load_answer_key,
    run_evaluation,
    summarize_records,
)
from domain_notice_extractor.evaluation_tasks import build_evaluation_tasks
from domain_notice_extractor.model_client import ModelResponse


class CorrectScriptedClient:
    def __init__(self, tasks):
        self.responses = [
            {
                "type": "final",
                "answer": json.dumps(task.expected),
            }
            for task in tasks
            for _ in range(3)
        ]
        self.requests = []

    def generate(self, prompt, model, temperature, seed, max_tokens, schema=None):
        self.requests.append(prompt)
        return ModelResponse(
            text=json.dumps(self.responses[len(self.requests) - 1]),
            prompt_tokens=4,
            completion_tokens=2,
        )


def test_task_definitions_are_twenty_and_expected_answers_are_not_in_prompts():
    corpus = load_notice_corpus()
    answer_key = load_answer_key()
    tasks = build_evaluation_tasks(corpus, answer_key)

    assert len(tasks) == 20
    assert len({task.task_id for task in tasks}) == 20
    deadline_task = next(
        task for task in tasks if task.task_id == "lookup-deadline-dn-001"
    )
    assert "2026-01-02" not in deadline_task.prompt()


def test_grader_checks_values_and_rejects_wrong_date_field():
    assert grade_answer(
        "completed",
        '{"deadline":"2026-01-02"}',
        {"deadline": "2026-01-02"},
    ) == {"verdict": "pass", "reason": "all_required_fields_match"}
    assert grade_answer(
        "completed",
        '{"deadline":"2026-04-05"}',
        {"deadline": None},
    ) == {"verdict": "fail", "reason": "field_mismatch:deadline"}


def test_evaluation_writes_sixty_records_and_computes_metrics(tmp_path):
    corpus = load_notice_corpus()
    answer_key = load_answer_key()
    tasks = build_evaluation_tasks(corpus, answer_key)
    client = CorrectScriptedClient(tasks)

    summary = run_evaluation(
        client,
        model="scripted",
        corpus=corpus,
        answer_key=answer_key,
        corpus_sha256="corpus-hash",
        answer_key_sha256="answer-hash",
        output_base=tmp_path,
    )

    records_path = tmp_path / summary["evaluation_id"] / "run_records.jsonl"
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == len(client.requests) == 60
    assert len({record["run_id"] for record in records}) == 60
    assert all(record["evaluation"]["grader"]["verdict"] == "pass" for record in records)
    assert summary["metrics"] == {
        "pass@3": 1.0,
        "pass^3": 1.0,
        "per_trial_pass_rate": 1.0,
    }
    assert summary["tokens"] == {"input": 240, "output": 120}
    assert (records_path.parent / "summary.md").is_file()
    assert all(
        json.loads(prompt.split("CONVERSATION:\n", 1)[1]) == []
        for prompt in client.requests
    )


def test_summary_computes_task_metrics_for_mixed_trial_outcomes():
    outcomes = {
        "task-a": [
            ("pass", "all_required_fields_match"),
            ("fail", "field_mismatch:deadline"),
            ("pass", "all_required_fields_match"),
        ],
        "task-b": [
            ("pass", "all_required_fields_match"),
            ("fail", "missing_final_answer"),
            ("fail", "missing_final_answer"),
        ],
    }
    records = [
        {
            "task_id": task_id,
            "status": "completed",
            "wall_clock_ms": elapsed,
            "cost": None,
            "tokens": {"input": 1, "output": 1},
            "evaluation": {
                "grader": {"verdict": verdict, "reason": reason},
            },
        }
        for elapsed, (task_id, (verdict, reason)) in enumerate(
            (
                (task_id, outcome)
                for task_id, trials in outcomes.items()
                for outcome in trials
            ),
            start=1,
        )
    ]

    summary = summarize_records(records)

    assert summary["metrics"] == {
        "pass@3": 1.0,
        "pass^3": 0.0,
        "per_trial_pass_rate": 0.5,
    }
    assert summary["common_failure_reasons"] == [
        {"reason": "missing_final_answer", "count": 2},
        {"reason": "field_mismatch:deadline", "count": 1},
    ]
    assert summary["wall_clock_ms"] == {"median": 3.5, "p95": 6.0}
    assert summary["cost_usd"] == {"total": None, "available_trials": 0}
