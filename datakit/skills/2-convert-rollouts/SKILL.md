---
name: 2-convert-rollouts
description: Step 2. Write a reproducible converter that turns native agent logs or robot demonstrations into rollouts.jsonl and frames/, avoiding the common real-world conversion pitfalls.
---

# Step 2: Convert to `rollouts.jsonl`

Rules: [data-format.md](../../docs/data-format.md) (format, anti-leakage, precision, granularity) and [collection-policy.md](../../docs/collection-policy.md) (layout, split, and tier labels).

## 1. Converter Setup

- Write `workspace/<slug>/staging/converter.py`, self-contained and reproducible.
- Support `--limit N` so the first run converts only 2-3 episodes for the visual check (and for `Custom + Adapter` zero-reupload submissions, the converter itself is staged into `contributions/<slug>/converter.py` alongside a 3-5 episode verified sample).
- Write frames under `workspace/<slug>/staging/frames/` and reference them with relative paths (`frames/...`). (`pack_submission.py` will later embed them into Parquet shards under `workspace/<slug>/hf_dataset/data/*.parquet` with zero loose frames uploaded, unless the user explicitly chooses `--format legacy_jsonl` or `--format custom_adapter`.)

## 2. Per-Episode Checklist

- One JSONL line per episode; images and current state in `user`, reasoning and action in `assistant`, cameras in contract order.
- `meta` carries `layout_id` (or the benchmark's equivalent), `success`, and when applicable `split` and `outcome_tier`.
- Respect the per-layout cap of your lane while selecting episodes.

## 3. Closed-Loop Rollouts (`native_agentic`)

- Keep the policy's original decision-time reasoning and action payload unchanged; tool calls, code, and discrete actions are valid payloads.
- **Strict causal boundary (no forward or reverse leakage)**: never copy post-execution environment receipts (`env_feedback`, `action_success`, `img_path`, `observation_path`) from raw rollout logs (such as `executable_plan` records) into `assistant`; emit only the predicted action or tool call in `assistant` and move execution receipts plus resulting frames into the next `tool` or `user` turn. Likewise, strip episode-outcome or post-step terminal flags (`terminated`, `success`, `future_success`, `gt_action`) from `user`/`tool` observation payloads.
- **Native tool-calling, code-as-policies & CLI agent traces**: preserve top-level `tools` (JSON Schema function declarations), `assistant.tool_calls` (with unique `id`, `function.name`, and JSON `function.arguments`), optional `reasoning_content` (or `<think>`), and `role: "tool"` responses (with matching `tool_call_id`, `name`, text/error output, and any tool-returned images). Keep `tool` responses and subsequent `user` frames faithful to the original harness protocol. Do not flatten structured `tool_calls` + `role: "tool"` into fake `user` text unless the upstream source had no tool-call structure.
- **Sanitation, retries, and multi-window episodes**: scrub host-local absolute paths (`/Users/...`, `/home/...`), secrets, API 429/529 retries, and unrelated shell plumbing; if removing a substantive intermediate step breaks causal continuity, split into a fresh window rather than stitching disconnected turns. Keep genuine syntax/guard-rejected retry turns in `messages` as causal history while masking them out of `supervise` so only valid/recovery decisions carry SFT loss. When compacted episodes span multiple rows sharing `meta.episode_id`, supervise each `tool_call_id` at most once across windows.
- Text-only feedback turns between camera turns are fine, and single-image active-perception / `Read` tool returns inside `role: "tool"` are natively supported.
- If an episode has an unsupervised prefix or masked retry turns, list only the supervised `assistant` indices in `supervise`.
- Open the dataset-named HTML locally and check the sample before sharing its Hugging Face link in the PR.

## 4. Demonstrations (`offline_demo_converted`): Common Pitfalls

1. **Too many turns**: pick sparse keyframes or action chunks instead of one turn per frame ([data-format.md](../../docs/data-format.md#6-turn-granularity-for-high-frequency-data)).
2. **LeRobot shared-video offsets**: when episodes share an MP4, `frame_index` is not the video frame index. Use each episode's timestamp / PTS, and decode the first and last frame of the first two episodes to confirm alignment before bulk extraction.
3. **Axis and gripper signs**: verify on one episode by comparing two frames with the recorded values ([physical-contract.md](../../docs/physical-contract.md#1-never-guess-physical-semantics)).
4. **Precision**: round as specified in [data-format.md](../../docs/data-format.md#5-numeric-precision); do not renormalize or shift actions.
5. **Named keys & EEF-interpretable observation state**: write decision-time proprioceptive `State` JSON in every observation turn and actions in `assistant` using the exact field names declared in `contract.json`. Prefer exporting physically interpretable EEF state (EEF position, orientation, and gripper state in a named frame; optionally alongside joint angles) whenever available or cleanly derivable from verified FK, and never drop `state` from converted observations.
6. **Natural numeric frame sorting & post-action image alignment**: never sort unpadded frame filenames lexicographically (`step_10.png` sorts before `step_2.png`); sort numerically by step index, and ensure Turn `k` receives the image captured **before** Turn `k`'s action (i.e. after Turn `k-1`'s execution), never a post-action screenshot of Turn `k`.
7. **Simulation replay verification (strongly recommended for simulation sources)**: after converting or relabeling simulation demos into keyframes/action chunks, replay the exported `assistant` actions back in the source simulator from the matching initial state (`layout_id` / `seed`) on a sample (3-5 episodes) or the full set to verify that actions remain physically executable and still solve the task; filter out trajectories broken by downsampling and note the replay pass rate (or note if the simulator is unavailable locally) in `dataset_meta.notes` ([physical-contract.md](../../docs/physical-contract.md#4-simulation-replay-verification-strongly-recommended-for-relabeled-sim-data)).
