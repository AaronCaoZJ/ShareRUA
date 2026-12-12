# ShareRUA Contribution Directory Template

Do **not** commit `<dataset-name>.html`, `.zip`, `frames/`, `.mp4`, `.parquet`, or `.tar` files into Git (`contributions/<slug>/` is capped at **1 MiB** and zero `.html` files).

Instead:
1. Convert and validate your dataset locally in an untracked folder (e.g. `workspace/<slug>/`).
2. Run `python3 datakit/scripts/pack_submission.py workspace/<slug>`.
   This automatically creates:
   - `workspace/<slug>/hf_dataset/` (pure HF upload directory including `README.md` and `<dataset-name>.html`)
   - `workspace/<slug>/pr_attachments/` (`PR_DESCRIPTION.md` & `<dataset-name>.zip` for attaching to the PR conversation)
   - `contributions/<slug>/` with ONLY lightweight files:
     - `submission.json` (metadata, contributor attribution, your Hugging Face dataset repo ID, holdout statement)
     - `contract.json` (physical camera, state, and action semantics)
     - `validation_report.json` (`status: "PASS"` cryptographic receipt)
     - `converter.py` (optional reproducible conversion script)
3. Upload the full dataset folder (including `<dataset-name>.html`) to your Hugging Face user/organization, open a Pull Request committing **only `contributions/<slug>/`**, and **drag & drop `<dataset-name>.zip` into the PR description/comment**.
