## 📦 ShareRUA Dataset Contribution

- **Dataset Slug**: ``
- **Contribution Type**: `new_dataset` / `public_dataset_conversion` / `keyframe_rationale_augmentation`
- **Target Data Source (`benchmark_id`)**: ``
- **Data Origin**: `evaluation_rollout` / `rl_rollout` / `teleop_demo` / `scripted_demo` / `public_dataset_conversion`
- **Source Track**: `native_agentic` / `offline_demo_converted`
- **Open-Source Hugging Face Repo (under your user/org)**: `https://huggingface.co/datasets/<your-org>/<dataset>`
- **HF `review.html` Link**: `https://huggingface.co/datasets/<your-org>/<dataset>/blob/main/review.html`

### 📎 Visual Review Attachment (`review.html.zip`)

<!-- Drag and drop your generated review.html.zip right here! (GitHub PR descriptions accept .zip attachments, not raw .html; do NOT commit review.html into git.) -->

### Contributor Checklist

- [ ] 📎 已将 `review.html.zip` 拖拽附加到本 PR 描述中（不要把 `review.html` 提交进 git 仓库）。
- [ ] Dataset（含根目录 `review.html`）is uploaded and **public** under our own Hugging Face account/organization (`<your-org>/<dataset>`), ready to be added to the official **[`huggingface.co/shareRUA` Collection](https://huggingface.co/shareRUA)** after merge.
- [ ] `python3 -m sharerua validate` passed with `"status": "PASS"` (`validation_report.json` included).
- [ ] Physical semantics (`cameras`, coordinate frame, units, control mode, gripper sign) are documented in `contract.json`.
- [ ] Visually inspected `review.html` in a browser: camera order, state values, `<think>` rationale (if any), and actions match without ground-truth/future leakage in `USER` turns.
- [ ] Verified evaluation split isolation against `registry/wishlist.json` holdout rules (`holdout_verified: true`).
- [ ] Only `contributions/<slug>/` files are committed in this PR（仅三个 JSON 与可选 `converter.py`，总大小 ≤ 1 MiB，**且不含任何 `.html` / `.zip`**；不要手动提交 `docs/data/*`，CI 会在合并后自动更新网站）。
