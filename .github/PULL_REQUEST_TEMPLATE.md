## 📦 ShareRUA Dataset Contribution

- **Dataset Slug**: ``
- **Contribution Type**: `new_dataset` / `public_dataset_conversion` / `keyframe_rationale_augmentation`
- **Target Benchmark (`benchmark_id`)**: ``
- **Source Track**: `native_agentic` / `offline_demo_converted`
- **Open-Source Hugging Face Repo (under your user/org)**: `https://huggingface.co/datasets/<your-org>/<dataset>`

### Contributor Checklist

- [ ] Dataset is uploaded and **public** under our own Hugging Face account/organization (`<your-org>/<dataset>`), ready to be added to the official **[`huggingface.co/shareRUA` Collection](https://huggingface.co/shareRUA)** after merge.
- [ ] `python3 -m sharerua validate` passed with `"status": "PASS"` (`validation_report.json` included).
- [ ] Physical semantics (`cameras`, coordinate frame, units, control mode, gripper sign) are documented in `contract.json`.
- [ ] Visually inspected `review.html` in a browser: camera order, state values, `<think>` rationale (if any), and actions match without ground-truth/future leakage in `USER` turns.
- [ ] Verified evaluation split isolation against `registry/wishlist.json` holdout rules (`holdout_verified: true`).
- [ ] Only `contributions/<slug>/` files are committed in this PR (do not commit raw media binaries or manually edited `docs/data/*` files; CI updates the live website automatically on merge).
