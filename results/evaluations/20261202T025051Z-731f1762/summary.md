# Local notice-agent evaluation

- Model: `qwen2.5:3b`
- Corpus SHA-256: `12a9b842a6405d20668b698f0c7f4c5b23bc5ccede10469598155a10462527d5`
- Answer-key SHA-256: `e1216bdf77ed6476842c6275cc7ed4c2e9b3ed140e7b4ffe9211a05d88454dca`
- Tasks / trials: 20 / 60
- pass@3: 0.400
- pass^3: 0.150
- Per-trial pass rate: 0.283
- Median elapsed time: 57425.887 ms
- p95 elapsed time: 133911.952 ms
- Total cost: unavailable USD

## Common failure reasons

- `terminal_status:malformed_reply`: 14
- `terminal_status:step_limit`: 12
- `invalid_json_answer`: 9
- `answer_is_not_an_object`: 4
- `field_mismatch:notice_ids`: 3
- `field_mismatch:notice_type`: 1

Run records, including each task prompt, fixture, expected result, grader verdict, trace, and run ID, are in `run_records.jsonl`.
