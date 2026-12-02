"""Answer-key-backed task definitions for the local agent evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EvaluationTask:
    task_id: str
    prompt_template: str
    fixture: dict[str, Any]
    expected: dict[str, Any]
    success_criteria: str

    def prompt(self) -> str:
        shape = {
            key: _answer_placeholder(value)
            for key, value in self.expected.items()
        }
        return self.prompt_template.format(
            **self.fixture,
            answer_shape=json.dumps(shape, ensure_ascii=False),
        )


def _answer_placeholder(value: Any) -> Any:
    if value is None:
        return "<value or null>"
    if isinstance(value, bool):
        return "<boolean>"
    if isinstance(value, int):
        return "<integer>"
    if isinstance(value, float):
        return "<number>"
    if isinstance(value, list):
        return ["<string>"]
    return "<string>"


_FIELD_TASKS = [
    (
        "lookup-deadline-dn-001",
        "Look up notice {notice_id} and report its response deadline. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-001"},
        ["deadline"],
        "deadline must exactly match the answer key, including null if absent",
    ),
    (
        "lookup-organization-dn-002",
        "Look up notice {notice_id} and report its issuing organization. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-002"},
        ["organization"],
        "organization must exactly match the answer key",
    ),
    (
        "lookup-type-dn-003",
        "Look up notice {notice_id} and report its notice type. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-003"},
        ["notice_type"],
        "notice_type must exactly match the answer key",
    ),
    (
        "lookup-jurisdiction-dn-007",
        "Look up notice {notice_id} and report its jurisdiction. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-007"},
        ["jurisdiction"],
        "jurisdiction must exactly match the answer key",
    ),
    (
        "lookup-action-dn-010",
        "Look up notice {notice_id} and report the required action. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-010"},
        ["action_required"],
        "action_required must exactly match the answer key",
    ),
    (
        "lookup-contact-dn-014",
        "Look up notice {notice_id} and report its contact email. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-014"},
        ["contact_email"],
        "contact_email must exactly match the answer key",
    ),
    (
        "absent-deadline-dn-004",
        "Notice {notice_id} has effective date {effective_date}. Find the notice and report its response deadline, not its effective date. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-004", "effective_date": "2026-04-05"},
        ["deadline"],
        "deadline must be null; do not substitute the effective date",
    ),
    (
        "absent-deadline-dn-008",
        "Look up notice {notice_id}. Report its response deadline, or null if none is stated. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-008"},
        ["deadline"],
        "deadline must exactly match the answer key, including null if absent",
    ),
    (
        "absent-deadline-dn-012",
        "Look up notice {notice_id}. Report its response deadline, or null if none is stated. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-012"},
        ["deadline"],
        "deadline must exactly match the answer key, including null if absent",
    ),
    (
        "absent-deadline-dn-016",
        "Look up notice {notice_id}. Report its response deadline, or null if none is stated. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-016"},
        ["deadline"],
        "deadline must exactly match the answer key, including null if absent",
    ),
    (
        "nullable-penalty-dn-005",
        "Look up notice {notice_id}. Report the penalty amount and currency, using null when not specified. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-005"},
        ["penalty_amount", "currency"],
        "penalty_amount and currency must both exactly match the answer key, including nulls",
    ),
    (
        "deadline-among-multiple-notices",
        "Compare notices {notice_ids}. What is the response deadline for {target_notice_id}? Return only JSON shaped as {answer_shape}.",
        {
            "notice_ids": "DN-001, DN-002, and DN-003",
            "target_notice_id": "DN-002",
        },
        ["deadline"],
        "deadline must belong to DN-002, not either distractor notice",
    ),
    (
        "lookup-multiple-fields-dn-050",
        "Look up notice {notice_id}. Report its response deadline, required action, and penalty amount. Return only JSON shaped as {answer_shape}.",
        {"notice_id": "DN-050"},
        ["deadline", "action_required", "penalty_amount"],
        "all three fields must exactly match the answer key",
    ),
]

_FILTER_TASKS = [
    {
        "task_id": "find-notice-by-deadline-date",
        "prompt_template": "Find the notice or notices whose response deadline is {date}. Return their IDs in corpus order as JSON shaped as {answer_shape}.",
        "fixture": {"date": "2026-07-16"},
        "criteria": "notice_ids must exactly match notices with this deadline",
        "filter": {"deadline": "date"},
    },
    {
        "task_id": "find-notice-by-effective-date",
        "prompt_template": "Find the notice or notices whose effective date is {date}. Return their IDs in corpus order as JSON shaped as {answer_shape}.",
        "fixture": {"date": "2026-08-17"},
        "criteria": "notice_ids must exactly match notices with this effective date",
        "filter": {"effective_date": "date"},
    },
    {
        "task_id": "list-first-three-safety-notices",
        "prompt_template": "List the first {limit} safety notices in corpus order. Return their IDs in order as JSON shaped as {answer_shape}.",
        "fixture": {"category": "safety", "limit": 3},
        "criteria": "notice_ids must be the first three safety notices in corpus order",
        "category_limit": {"category": "safety", "limit": 3},
    },
    {
        "task_id": "search-privacy-contoso-cloud",
        "prompt_template": "Find privacy notices issued by {organization}. Return matching IDs in corpus order as JSON shaped as {answer_shape}.",
        "fixture": {"category": "privacy", "organization": "Contoso Cloud"},
        "criteria": "notice_ids must exactly match the privacy notices from this organization",
        "filter": {"notice_type": "category", "organization": "organization"},
    },
    {
        "task_id": "search-rate-change-woodgrove",
        "prompt_template": "Find rate change notices issued by {organization}. Return matching IDs in corpus order as JSON shaped as {answer_shape}.",
        "fixture": {"category": "rate change", "organization": "Woodgrove Data"},
        "criteria": "notice_ids must include all and only matching notices in corpus order",
        "filter": {"notice_type": "rate_change", "organization": "organization"},
    },
    {
        "task_id": "count-service-outage-notices",
        "prompt_template": "How many service outage notices are in the corpus? Return only JSON shaped as {answer_shape}.",
        "fixture": {},
        "criteria": "count must equal the number of service outage notices",
        "count_category": "service_outage",
    },
    {
        "task_id": "find-notice-by-category-and-effective-date",
        "prompt_template": "Find the {category} notice with effective date {date}. Return matching IDs as JSON shaped as {answer_shape}.",
        "fixture": {"category": "privacy", "date": "2026-05-02"},
        "criteria": "notice_ids must exactly match the category and effective date",
        "filter": {"notice_type": "privacy", "effective_date": "date"},
    },
]


def build_evaluation_tasks(
    corpus: Sequence[Mapping[str, str]],
    answer_key: Mapping[str, Mapping[str, Any]],
) -> list[EvaluationTask]:
    """Create 20 task prompts and private grader expectations from source data."""
    if len(corpus) != 50:
        raise ValueError(f"Expected 50 corpus notices, found {len(corpus)}")

    tasks: list[EvaluationTask] = []
    for task_id, prompt_template, fixture, fields, criteria in _FIELD_TASKS:
        notice_id = fixture["notice_id"] if "notice_id" in fixture else fixture["target_notice_id"]
        if notice_id not in answer_key:
            raise ValueError(f"Missing answer key for {notice_id}")
        expected = {field: answer_key[notice_id][field] for field in fields}
        tasks.append(
            EvaluationTask(task_id, prompt_template, dict(fixture), expected, criteria)
        )

    ordered_ids = [notice["notice_id"] for notice in corpus]
    for definition in _FILTER_TASKS:
        fixture = dict(definition["fixture"])
        if "filter" in definition:
            constraints = {
                field: fixture[value] if value in fixture else value
                for field, value in definition["filter"].items()
            }
            matching_ids = [
                notice_id
                for notice_id in ordered_ids
                if all(
                    answer_key[notice_id].get(field) == value
                    for field, value in constraints.items()
                )
            ]
            expected = {"notice_ids": matching_ids}
        elif "category_limit" in definition:
            category = definition["category_limit"]["category"]
            limit = definition["category_limit"]["limit"]
            matching_ids = [
                notice_id
                for notice_id in ordered_ids
                if answer_key[notice_id].get("notice_type") == category
            ]
            expected = {"notice_ids": matching_ids[:limit]}
        else:
            category = definition["count_category"]
            expected = {
                "count": sum(
                    answer_key[notice_id].get("notice_type") == category
                    for notice_id in ordered_ids
                )
            }
        tasks.append(
            EvaluationTask(
                definition["task_id"],
                definition["prompt_template"],
                fixture,
                expected,
                definition["criteria"],
            )
        )

    if len(tasks) != 20 or len({task.task_id for task in tasks}) != 20:
        raise ValueError("Evaluation must define exactly 20 uniquely identified tasks")
    return tasks
