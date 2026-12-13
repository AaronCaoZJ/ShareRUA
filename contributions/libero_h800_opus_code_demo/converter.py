#!/usr/bin/env python3
"""Convert H800 Claude-Code-Opus native closed-loop logs (claude-stream.jsonl) to ShareRUA format."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import shutil
from typing import Any


LEASE_RE = re.compile(r"leases/[A-Za-z0-9_-]{8,}")
SLUG = "libero_h800_opus_code_demo"
HF_DATASET_ID = "dannyXSC/libero-h800-opus-code-demo"


def sanitize_text(text: str, run_cwd: str) -> str:
    """Normalize host-specific absolute paths and redact local lease tokens."""
    out = text
    if run_cwd:
        out = out.replace(run_cwd, "/workspace")
        # Also normalize the host user root derived from run_cwd
        parts = Path(run_cwd).parts
        if len(parts) >= 3 and parts[0] == "/" and parts[1] in {"data", "home", "Users"}:
            user_root = f"/{parts[1]}/{parts[2]}"
            user_name = parts[2]
            out = out.replace(f"/home/{user_name}", "/home/agent")
            out = out.replace(user_root, "/workspace")
            out = re.sub(rf"\b{re.escape(user_name)}\b", "agent", out)
    out = re.sub(
        r"/(?:data|home)/[^/\s\"']+/project/agent-for-robot/tasks/[^/\s\"']+/runs/task-\d+/level-\d+/[0-9a-f]+-j\d+",
        "/workspace",
        out,
    )
    out = re.sub(
        r"/(?:data|home)/[^/\s\"']+/project/agent-for-robot/tasks/[^/\s\"']+/batches/[^/\s\"']+/program-prior-snapshot",
        "/workspace/program-prior-snapshot",
        out,
    )
    out = LEASE_RE.sub("leases/REDACTED", out)
    return out


def sanitize_obj(obj: Any, run_cwd: str) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj, run_cwd)
    if isinstance(obj, list):
        return [sanitize_obj(x, run_cwd) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v, run_cwd) for k, v in obj.items()}
    return obj


def build_contract() -> dict[str, Any]:
    return {
        "schema_version": "sharerua.contract.v1",
        "embodiment": "franka_panda_single_arm",
        "control_frequency_hz": 20.0,
        "cameras": [
            {
                "id": "on_demand_rgb",
                "role": "on_demand_camera_read (agentview_rgb or wrist_rgb requested via Read tool)",
                "resolution": [640, 640],
                "notes": "In this native code-execution harness, the agent reads 640x640 agentview_rgb or wrist_rgb frames on demand via the Read tool; each image turn contains the exact frame observed by the agent at decision time.",
            }
        ],
        "state_spec": {
            "coordinate_frame": "world",
            "fields": [
                {
                    "name": "tool_observation",
                    "shape": [1],
                    "unit": "text_and_rgb_receipt",
                    "description": "Execution receipts from Bash/Read/Write/Edit tools plus on-demand 640x640 RGB frames. Underlying LIBERO Level-4 state provides MuJoCo world-frame robot0_eef_pos (m), robot0_eef_quat [qx,qy,qz,qw], robot0_gripper_qpos (m), robot0_joint_pos (rad), force/torque, and calibrated depth.",
                }
            ],
        },
        "action_spec": {
            "control_mode": "claude_code_tool_calls",
            "coordinate_frame": "world",
            "fields": [
                {
                    "name": "tool_call",
                    "shape": [1],
                    "unit": "tool_code_string",
                    "description": "Serialized Claude Code tool calls (Bash, Read, Write, Edit) that inspect files/images, author Python geometry/control scripts, and invoke LiberoClient.step(action) with 7-DoF MuJoCo world-frame OSC delta commands ([-1,1] -> +-0.05 m / +-0.5 rad, gripper negative=open, positive=close). Final turn is a completion text summary.",
                }
            ],
        },
    }


def build_submission() -> dict[str, Any]:
    return {
        "schema_version": "sharerua.submission.v1",
        "slug": SLUG,
        "title": "LIBERO Native Code-Agent Rollouts (Claude Code Opus, 3-Suite Demo)",
        "summary": "3-episode native closed-loop code-execution demo converted from H800 Claude-Code-Opus LIBERO runs across libero_goal, libero_spatial, and libero_object. Preserves native <think> rationales, Bash/Read/Write/Edit tool calls (including authored Python control code), execution receipts, and on-demand RGB frames, with host paths and local lease tokens sanitized.",
        "benchmark_id": "libero",
        "contribution_type": "new_dataset",
        "source_track": "native_agentic",
        "cot_source": "native",
        "dataset_split": "train",
        "training_eligible": True,
        "contributors": [
            {
                "name": "Sicheng Xie",
                "github": "dannyXSC",
                "hf": "dannyXSC",
                "affiliation": "StarVLA / MSRA",
            }
        ],
        "hf_dataset_id": HF_DATASET_ID,
        "license": "MIT",
        "holdout_verified": True,
        "holdout_statement": "Verified train-only demo: 1 verified successful run each from libero_goal, libero_spatial, and libero_object; zero libero_10 (LIBERO-Long) episodes included.",
        "submitted_at": "2026-12-13",
        "dataset_meta": {
            "data_origin": "evaluation_rollout",
            "rollout_method": "claude_code_opus_program_prior",
            "cot_pattern": "code_execution_trace",
            "harness": "agent-for-robot-libero-gateway",
            "policy_or_agent": "Claude Code (claude-opus-5) with program-prior workspace",
            "environment": "LIBERO (MuJoCo Level-4 RGB+Depth+Proprioception, 20 Hz OSC)",
            "task_families": ["libero_goal", "libero_spatial", "libero_object"],
            "success_filter": "success_only",
            "collection_period": "2026-09",
            "language": "en",
            "notes": "Native multi-turn code-execution traces from claude-stream.jsonl + PROMPT.md (3/204 successful runs; libero_10 excluded). Host paths normalized to /workspace and local HTTP lease IDs redacted.",
        },
    }


def format_tool_call(name: str, tool_input: Any) -> str:
    payload = {"name": name, "arguments": tool_input}
    return "<tool_call>\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n</tool_call>"


def convert_episode(ep_dir: Path, out_dir: Path, frames_root: Path) -> dict[str, Any]:
    manifest = json.loads((ep_dir / "libero-artifacts" / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((ep_dir / "libero-artifacts" / "result.json").read_text(encoding="utf-8"))
    prompt_raw = (ep_dir / "PROMPT.md").read_text(encoding="utf-8").strip()
    stream_lines = [
        json.loads(line)
        for line in (ep_dir / "logs" / "claude-stream.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    run_cwd = str(stream_lines[0].get("cwd", ""))
    exp = manifest["experiment"]
    suite = str(exp["task"]["benchmark"])
    task_id = int(exp["task"]["task_id"])
    seed = int(exp["seed"])
    instruction = str(manifest["instruction"])
    if suite not in {"libero_goal", "libero_spatial", "libero_object"}:
        raise ValueError(f"Ineligible suite for train split: {suite}")
    if result.get("success") is not True:
        raise ValueError(f"Episode is not successful: {ep_dir}")

    ep_slug = f"{suite}_t{task_id:02d}_s{seed:02d}"
    ep_frames_dir = frames_root / ep_slug
    ep_frames_dir.mkdir(parents=True, exist_ok=True)

    # Merge consecutive assistant/user stream events into strict alternating turns
    raw_turns: list[dict[str, Any]] = []
    tool_id_to_meta: dict[str, dict[str, str]] = {}

    for ev in stream_lines:
        etype = ev.get("type")
        if etype not in {"assistant", "user"}:
            continue
        msg = ev.get("message") or {}
        role = msg.get("role") or etype
        content = msg.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        for blk in blocks:
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                tid = str(blk.get("id") or "")
                tname = str(blk.get("name") or "")
                tinp = blk.get("input") or {}
                fpath = str(tinp.get("file_path") or "") if isinstance(tinp, dict) else ""
                if tid:
                    tool_id_to_meta[tid] = {"name": tname, "file_path": fpath}
        if raw_turns and raw_turns[-1]["role"] == role:
            raw_turns[-1]["blocks"].extend(blocks)
        else:
            raw_turns.append({"role": role, "blocks": list(blocks)})

    system_content = sanitize_text(prompt_raw, run_cwd)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_content},
        {
            "role": "user",
            "content": (
                f"Task: {instruction}\n"
                f"Benchmark: {suite} (task_id={task_id}, seed={seed}).\n"
                "Workspace: /workspace\n"
                "Available tools: Bash, Read, Write, Edit.\n"
                "Begin autonomous execution and inspect AGENT_API.md, workspace files, and observations as needed."
            ),
        },
    ]
    supervise: list[int] = []
    img_counter = 0

    for turn_idx, turn in enumerate(raw_turns):
        role = turn["role"]
        blocks = turn["blocks"]

        if role == "assistant":
            think_parts: list[str] = []
            body_parts: list[str] = []
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "thinking":
                    th = sanitize_text(str(blk.get("thinking") or "").strip(), run_cwd)
                    if th:
                        think_parts.append(th)
                elif btype == "text":
                    tx = sanitize_text(str(blk.get("text") or "").strip(), run_cwd)
                    if tx:
                        body_parts.append(tx)
                elif btype == "tool_use":
                    tname = str(blk.get("name") or "tool")
                    tinp = sanitize_obj(blk.get("input") or {}, run_cwd)
                    body_parts.append(format_tool_call(tname, tinp))

            if not body_parts:
                continue

            parts: list[str] = []
            if think_parts:
                parts.append("<think>\n" + "\n\n".join(think_parts) + "\n</think>")
            parts.append("\n\n".join(body_parts))
            messages.append({"role": "assistant", "content": "\n".join(parts)})
            supervise.append(len(messages) - 1)

        elif role == "user":
            content_blocks: list[dict[str, Any]] = []
            text_chunks: list[str] = []

            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    meta = tool_id_to_meta.get(tid, {})
                    tname = meta.get("name", "tool")
                    tpath = sanitize_text(meta.get("file_path", ""), run_cwd)
                    header = f"[tool_result: {tname}]" + (f" ({tpath})" if tpath else "")
                    tr_content = blk.get("content")
                    if isinstance(tr_content, str):
                        cleaned = sanitize_text(tr_content, run_cwd).strip()
                        text_chunks.append(f"{header}\n{cleaned}" if cleaned else f"{header}\n(empty output)")
                    elif isinstance(tr_content, list):
                        sub_texts: list[str] = []
                        for item in tr_content:
                            if not isinstance(item, dict):
                                continue
                            itype = item.get("type")
                            if itype == "image":
                                src = item.get("source") or {}
                                b64_data = src.get("data") or ""
                                media_type = str(src.get("media_type") or "image/jpeg")
                                ext = ".png" if "png" in media_type else ".jpg"
                                raw_bytes = base64.b64decode(b64_data)
                                cam_hint = Path(tpath).parent.name if tpath else "rgb"
                                frame_hint = Path(tpath).stem if tpath else f"img{img_counter:02d}"
                                img_rel = f"frames/{ep_slug}/img{img_counter:02d}_{cam_hint}_{frame_hint}{ext}"
                                (out_dir / img_rel).write_bytes(raw_bytes)
                                img_counter += 1
                                content_blocks.append({"type": "image", "image": img_rel})
                                sub_texts.append(f"Loaded RGB observation ({cam_hint}/{frame_hint}{ext}).")
                            elif itype == "text":
                                tx = sanitize_text(str(item.get("text") or "").strip(), run_cwd)
                                if tx:
                                    sub_texts.append(tx)
                        if sub_texts:
                            text_chunks.append(f"{header}\n" + "\n".join(sub_texts))
                elif btype == "text":
                    tx = sanitize_text(str(blk.get("text") or "").strip(), run_cwd)
                    if tx:
                        text_chunks.append(tx)

            if content_blocks:
                if text_chunks:
                    content_blocks.append({"type": "text", "text": "\n\n".join(text_chunks)})
                messages.append({"role": "user", "content": content_blocks})
            elif text_chunks:
                messages.append({"role": "user", "content": "\n\n".join(text_chunks)})

    return {
        "uid": f"libero_h800_opus_code_{ep_slug}",
        "messages": messages,
        "supervise": supervise,
        "meta": {
            "episode_id": ep_slug,
            "benchmark": "libero",
            "suite_or_task": f"{suite}/task_{task_id:02d}_{instruction.replace(' ', '_')[:48]}",
            "layout_id": f"{suite}_t{task_id:02d}_init_state_{seed}",
            "split": "train",
            "success": True,
            "success_evidence": f"libero-artifacts/result.json status=completed, success=True, steps={result['steps']}",
            "native_sim_steps": int(result["steps"]),
            "agent_model": str(stream_lines[0].get("model", "claude-opus-5")),
            "source_stream_events": len(stream_lines),
        },
    }


def convert(raw_root: Path, out_dir: Path, limit: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_root = out_dir / "frames"
    if frames_root.exists():
        shutil.rmtree(frames_root)
    frames_root.mkdir(parents=True, exist_ok=True)

    (out_dir / "contract.json").write_text(
        json.dumps(build_contract(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "submission.json").write_text(
        json.dumps(build_submission(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    ep_dirs = sorted(p for p in raw_root.iterdir() if p.is_dir())
    if limit is not None:
        ep_dirs = ep_dirs[:limit]

    records = [convert_episode(ep_dir, out_dir, frames_root) for ep_dir in ep_dirs]
    rollouts_path = out_dir / "rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    shutil.copy2(Path(__file__), out_dir / "converter.py")
    print(f"Converted {len(records)} native code-execution episodes into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="Directory of raw H800 LIBERO agent runs")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(f"workspace/{SLUG}/hf_dataset"),
        help="Output ShareRUA hf_dataset directory",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    convert(args.raw_root, args.out_dir, limit=args.limit)


if __name__ == "__main__":
    main()
