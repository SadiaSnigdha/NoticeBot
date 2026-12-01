import json
import socket
import time
from dataclasses import dataclass
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError


@dataclass(frozen=True)
class ModelResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 300,
        retries: int = 3,
        retry_delay: float = 1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = max(1, retries)
        self.retry_delay = retry_delay

    def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        seed: int,
        max_tokens: int,
        schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": max_tokens,
            },
        }
        if schema is not None:
            payload["format"] = schema

        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                with request.urlopen(http_request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                break
            except (
                HTTPError,
                URLError,
                TimeoutError,
                socket.timeout,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt < self.retries:
                    print(
                        f"Ollama request failed (attempt {attempt}/{self.retries}); "
                        f"retrying in {self.retry_delay:.0f}s...",
                        flush=True,
                    )
                    time.sleep(self.retry_delay)
        else:
            raise RuntimeError(
                f"Ollama request failed after {self.retries} attempts "
                f"for model '{model}' at {self.base_url}/api/generate"
            ) from last_error

        if "error" in result:
            raise RuntimeError(
                f"Ollama returned an error for model '{model}': {result['error']}"
            )
        return ModelResponse(
            text=result.get("response", ""),
            prompt_tokens=int(result.get("prompt_eval_count", 0)),
            completion_tokens=int(result.get("eval_count", 0)),
        )
