from pathlib import Path

from domain_notice_extractor.experiment import run_experiment
from domain_notice_extractor.ledger import Ledger
from domain_notice_extractor.model_client import ModelResponse


class ExactClient:
    def __init__(self, predicted):
        self.predicted = predicted

    def generate(self, prompt, model, temperature, seed, max_tokens, schema=None):
        import json

        return ModelResponse(
            text=json.dumps(self.predicted),
            prompt_tokens=100,
            completion_tokens=20,
        )


def test_experiment_runs_both_methods(tmp_path):
    import json

    answer = {
        "schema_version": 1,
        "notice_id": "DN-001",
        "notice_type": "compliance",
        "organization": "Example",
        "jurisdiction": "Ontario",
        "effective_date": "2026-01-15",
        "deadline": None,
        "action_required": "Submit the report",
        "penalty_amount": None,
        "currency": None,
        "contact_email": "notice@example.com",
    }
    ledger = Ledger(tmp_path)
    report = run_experiment(
        corpus=[{"notice_id": "DN-001", "text": "Example notice"}],
        answer_key={"DN-001": answer},
        client=ExactClient(answer),
        ledger=ledger,
        model="test-model",
        temperature=0.0,
        seed=42,
        max_tokens=512,
        runs=3,
        output_dir=tmp_path,
    )

    assert report["methods"]["prompt_only"]["runs"][0]["invalid_rate"] == 0
    assert report["methods"]["grammar_constrained"]["runs"][0]["field_accuracy"] == 1
    assert ledger.totals()["prompt_only"]["calls"] == 3
