## ShareRUA Dataset Contribution

> Tip: Running `python3 datakit/scripts/pack_submission.py workspace/<slug>` automatically generates a pre-filled `workspace/<slug>/pr_attachments/PR_DESCRIPTION.md` that you can paste right here.

- **Dataset Slug**: `contributions/<slug>/`
- **Benchmark / Scene**: `<benchmark_id or custom_<name>>`
- **Public Hugging Face Dataset**: `https://huggingface.co/datasets/<your-hf-org>/<dataset-name>`
- **Dataset Split**: `train` / `eval` / `split_by_episode_meta` (`training_eligible`: `true` / `false`)
- **Rollout Method & CoT Pattern**: `<rollout_method>` / `<cot_pattern>`
- **Outcome Tier (required for real-robot)**: `success_complete` / `goal_directed_partial` / `split_by_episode_meta` / N/A
- **Declared Action Space (`contract.json`)**: `<control_mode>, <N> DoF, <coordinate_frame>`
- **Contributors (Public Wall & ShareRUA Technical Report Co-Authorship)**: Name (Affiliation, @github)

### Checklist
- [ ] Confirmed the Hugging Face dataset matches the submitted format tier and the access policy for this review.
- [ ] `python3 datakit/scripts/validate.py workspace/<slug>` returned `status: "PASS"`.
- [ ] Visually inspected `<dataset-name>.html` (synchronized cameras, zero GT/future leakage in `user` messages, accurate physical units/gripper sign).
- [ ] Committed **ONLY** `contributions/<slug>/` (`<= 1 MiB`, zero `.html` / `.zip`, zero edits to `portal/*`, `datakit/*`, or other contributors' folders).

### Interactive preview

<!-- Paste the Hugging Face download link to <dataset-name>.html. For a custom adapter without a hosted preview, describe how to reproduce the sample locally. -->
