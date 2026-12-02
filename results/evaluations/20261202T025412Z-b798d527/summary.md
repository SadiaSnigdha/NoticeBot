# Local notice-agent evaluation

- Model: `qwen2.5:3b`
- Corpus SHA-256: `12a9b842a6405d20668b698f0c7f4c5b23bc5ccede10469598155a10462527d5`
- Answer-key SHA-256: `e1216bdf77ed6476842c6275cc7ed4c2e9b3ed140e7b4ffe9211a05d88454dca`
- Tasks / trials: 20 / 60
- pass@3: 0.550
- pass^3: 0.150
- Per-trial pass rate: 0.333
- Median elapsed time: 61992.802 ms
- p95 elapsed time: 145196.446 ms
- Total cost: unavailable USD

## Common failure reasons

- `terminal_status:malformed_reply`: 12
- `terminal_status:step_limit`: 11
- `invalid_json_answer`: 10
- `answer_is_not_an_object`: 3
- `field_mismatch:notice_type`: 2
- `field_mismatch:notice_ids`: 2

Run records, including each task prompt, fixture, expected result, grader verdict, trace, and run ID, are in `run_records.jsonl`.
