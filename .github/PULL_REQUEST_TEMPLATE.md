## 📦 ShareRUA Dataset Contribution

- **Dataset Slug**: ``
- **Target Benchmark (`benchmark_id`)**: ``
- **Source Track**: `native_agentic` / `offline_demo_converted`
- **Hugging Face Dataset URL**: `https://huggingface.co/datasets/...`

### Checklist

- [ ] `python3 -m sharerua validate` passed with `"status": "PASS"` (`validation_report.json` included).
- [ ] Physical semantics (`cameras`, coordinate frame, units, control mode, gripper sign) are documented in `contract.json`.
- [ ] Visually inspected `review.html` in a browser: camera order, state values, `<think>` rationale (if any), and actions match without ground-truth/future leakage in `USER` turns.
- [ ] Verified evaluation split isolation against `registry/wishlist.json` holdout rules (`holdout_verified: true`).
- [ ] Full media (`rollouts.jsonl` + `frames/`) uploaded to Hugging Face; no large media binaries committed to Git.
