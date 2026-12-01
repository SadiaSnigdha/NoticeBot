import json
from urllib.error import URLError

from domain_notice_extractor.model_client import OllamaClient


class SuccessfulResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return json.dumps({
            "response": "{\"schema_version\": 1}",
            "prompt_eval_count": 10,
            "eval_count": 5,
        }).encode("utf-8")


def test_generate_retries_after_connection_error(monkeypatch):
    attempts = 0

    def fake_urlopen(http_request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise URLError("not ready")
        return SuccessfulResponse()

    monkeypatch.setattr(
        "domain_notice_extractor.model_client.request.urlopen",
        fake_urlopen,
    )

    client = OllamaClient(retries=2, retry_delay=0)
    response = client.generate(
        prompt="test",
        model="qwen2.5:7b",
        temperature=0,
        seed=42,
        max_tokens=512,
    )

    assert attempts == 2
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 5
