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
- **Strict causal boundary (no forward or reverse leakage)**: never copy post-execution environment receipts (`env_feedback`, `action_success`, `img_path`, `observation_path`) from raw rollout logs (such as `executable_plan` records) into `assistant`; emit only the predicted action in `assistant` and move execution receipts plus resulting frames into the next `user` turn. Likewise, strip episode-outcome or post-step terminal flags (`terminated`, `success`, `future_success`, `gt_action`) from `user` state payloads.
- Tool-calling traces (`role="tool"`, `assistant.tool_calls`): map tool execution outputs (and returned camera frames) into `role="user"` feedback turns, and serialize `tool_calls` into the `assistant` `content` string. If a final assistant message has no `tool_calls` (a completion summary), keep it as plain visible text rather than wrapping it in `<think>` alone.
- Text-only feedback turns between camera turns are fine.
- If an episode has an unsupervised prefix (e.g. an error before a teacher recovery), list only the supervised `assistant` indices in `supervise`.
- Keep `<dataset-name>.zip` under 10 MiB for GitHub PR attachment (thumbnails are auto-compressed when Pillow or macOS `sips` is available; otherwise pass `--max-episodes 3`).

## 4. Demonstrations (`offline_demo_converted`): Common Pitfalls

1. **Too many turns**: pick sparse keyframes or action chunks instead of one turn per frame ([data-format.md](../../docs/data-format.md#6-turn-granularity-for-high-frequency-data)).
2. **LeRobot shared-video offsets**: when episodes share an MP4, `frame_index` is not the video frame index. Use each episode's timestamp / PTS, and decode the first and last frame of the first two episodes to confirm alignment before bulk extraction.
3. **Axis and gripper signs**: verify on one episode by comparing two frames with the recorded values ([physical-contract.md](../../docs/physical-contract.md#1-never-guess-physical-semantics)).
4. **Precision**: round as specified in [data-format.md](../../docs/data-format.md#5-numeric-precision); do not renormalize or shift actions.
5. **Named keys**: write state and action with the same field names as `contract.json`.
6. **Natural numeric frame sorting & post-action image alignment**: never sort unpadded frame filenames lexicographically (`step_10.png` sorts before `step_2.png`); sort numerically by step index, and ensure Turn `k` receives the image captured **before** Turn `k`'s action (i.e. after Turn `k-1`'s execution), never a post-action screenshot of Turn `k`.
