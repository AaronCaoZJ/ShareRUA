# ShareRUA Contribution Directory Template

Do **not** commit `review.html`, `.zip`, `frames/`, `.mp4`, `.parquet`, or `.tar` files into Git (`contributions/<slug>/` is capped at **1 MiB** and zero `.html` files).

Instead:
1. Convert and validate your dataset locally in an untracked folder (e.g. `workspace/<slug>/`).
2. Run `python3 -m sharerua pack-submission workspace/<slug>`.
   This automatically creates:
   - `workspace/<slug>/hf_dataset/` (pure HF upload directory including `README.md` and `review.html`)
   - `workspace/<slug>/pr_attachments/` (`PR_DESCRIPTION.md` & `review.html.zip` for attaching to the PR conversation)
   - `contributions/<slug>/` with ONLY lightweight files:
     - `submission.json` (metadata, contributor attribution, your Hugging Face dataset repo ID, holdout statement)
     - `contract.json` (physical camera, state, and action semantics)
     - `validation_report.json` (`status: "PASS"` cryptographic receipt)
     - `converter.py` (optional reproducible conversion script)
3. Upload the full dataset folder (including `review.html`) to your Hugging Face user/organization, open a Pull Request committing **only `contributions/<slug>/`**, and **drag & drop `review.html.zip` into the PR description/comment**.
