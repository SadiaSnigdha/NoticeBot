import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def schema():
    return json.loads(
        (ROOT / "schemas" / "notice_v1.json").read_text(encoding="utf-8")
    )


def valid_notice():
    return {
        "schema_version": 1,
        "notice_id": "DN-CONTRACT-001",
        "notice_type": "compliance",
        "organization": "Example Authority",
        "jurisdiction": "Ontario",
        "effective_date": "2026-01-15",
        "deadline": "2026-02-15",
        "action_required": "Submit the report",
        "penalty_amount": 125.0,
        "currency": "CAD",
        "contact_email": "notices@example.com",
    }


def validate(instance, schema):
    Draft202012Validator.check_schema(schema)
    return list(
        Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(instance)
    )


def test_additive_change_is_accepted(schema):
    additive = copy.deepcopy(schema)
    additive["properties"]["reviewed_by"] = {
        "type": "string",
        "minLength": 1,
    }

    notice = valid_notice()
    notice["reviewed_by"] = "A. Reviewer"
    assert validate(notice, additive) == []


def test_breaking_change_is_rejected(schema):
    breaking = copy.deepcopy(schema)
    breaking["properties"]["notice_id"]["type"] = "integer"
    breaking["required"].remove("deadline")
    notice = valid_notice()

    assert validate(notice, breaking)
