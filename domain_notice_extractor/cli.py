import argparse
import json
from pathlib import Path

from .experiment import run_experiment
from .ledger import Ledger
from .model_client import OllamaClient


ROOT = Path(__file__).resolve().parent.parent


def load_experiment_data() -> tuple[list[dict], dict]:
    corpus = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    answer_key = json.loads(
        (ROOT / "data" / "answer_key.json").read_text(encoding="utf-8")
    )
    if len(corpus) != 50:
        raise ValueError(f"Expected 50 notices, found {len(corpus)}")
    return corpus, answer_key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare prompt-only and grammar-constrained notice extraction."
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--input-cost", type=float, default=0.0)
    parser.add_argument("--output-cost", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args(argv)

    corpus, answer_key = load_experiment_data()
    ledger = Ledger(
        args.output_dir,
        input_cost_per_million=args.input_cost,
        output_cost_per_million=args.output_cost,
    )
    client = OllamaClient(
        args.base_url,
        timeout=args.timeout,
        retries=args.retries,
    )
    try:
        run_experiment(
            corpus=corpus,
            answer_key=answer_key,
            client=client,
            ledger=ledger,
            model=args.model,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            runs=args.runs,
            output_dir=args.output_dir,
        )
    except KeyboardInterrupt:
        ledger.save()
        print(
            "\nExperiment interrupted. Completed calls were saved to "
            f"{args.output_dir / 'ledger.csv'}",
            flush=True,
        )
        return 130
    except RuntimeError as exc:
        ledger.save()
        print(f"Experiment failed: {exc}", flush=True)
        print(
            "Verify Ollama with 'ollama list' and "
            "'curl.exe http://127.0.0.1:11434/api/tags'",
            flush=True,
        )
        return 1
    print(f"Wrote report and ledger to {args.output_dir}")
    return 0
