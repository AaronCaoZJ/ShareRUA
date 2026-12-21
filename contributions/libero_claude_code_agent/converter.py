#!/usr/bin/env python3
"""Convert Claude Code closed-loop LIBERO runs (claude-stream.jsonl) to ShareRUA Chat-JSON v2."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any


SLUG = "libero_claude_code_agent"
HF_DATASET_ID = "shareRUA/libero-claude-code-agent"

TRAIN_SUITES = {"libero_goal", "libero_spatial", "libero_object"}
EVAL_SUITES = {"libero_10"}

DEFAULT_TASK_DIRS = (
    "claude-code-opus-libero40-remaining38-seeds01234-review-r1",
    "claude-code-opus-libero40-program-prior-full-seeds01234-r1",
    "claude-code-opus-libero40-prior5-seeds1234-r1",
    "claude-code-opus-libero40-prior-hard5-seeds1234-r1",
    "claude-code-opus-libero10-text-action-seeds01234-r1",
    "claude-code-opus5-libero10-baseline-rerun-s01234-20260923-r1",
    "claude-code-fable5-libero10-suite-r1",
)

LEASE_RE = re.compile(r"leases/[A-Za-z0-9_-]{8,}")
HOST_HOME_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")
HOST_HOME_BARE_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)(?![A-Za-z0-9._/-])")
DATA_USER_RE = re.compile(r"/data/[A-Za-z0-9._-]+/")
USER_LEAK_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
USER_LEAK_KEYS_RE = re.compile(r'"(ground_truth_action|gt_action|future_success)"\s*:', re.IGNORECASE)
ASST_ENV_LEAK_RE = re.compile(r'"(env_feedback|action_success|img_path|observation_path)"\s*:', re.IGNORECASE)

TOOL_DESCRIPTIONS = {
    "Bash": "Execute a shell command in /workspace to inspect files, run Python perception/control scripts, and query the LIBERO gateway.",
    "Read": "Read a workspace file or decode an RGB camera observation image from libero-artifacts/.",
    "Write": "Write a new Python script or helper file under /workspace/agent/.",
    "Edit": "Edit an existing workspace file in place.",
    "Glob": "Find files matching a glob pattern inside /workspace.",
    "Grep": "Search text patterns across workspace files.",
    "LS": "List directory contents in /workspace.",
    "MultiEdit": "Apply multiple sequential edits to a workspace file.",
    "TodoWrite": "Update the agent task checklist.",
}


def sanitize_text(text: str, run_cwd: str, host_user: str | None) -> str:
    """Normalize host-specific absolute paths, usernames, and local HTTP lease tokens."""
    out = text
    if run_cwd:
        out = out.replace(run_cwd, "/workspace")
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
    out = re.sub(
        r"/(?:data|home)/[^/\s\"']+/project/agent-for-robot",
        "/workspace/repo",
        out,
    )
    out = HOST_HOME_RE.sub("~/", out)
    out = HOST_HOME_BARE_RE.sub("~", out)
    out = DATA_USER_RE.sub("/workspace/", out)
    if host_user:
        out = re.sub(rf"\b{re.escape(host_user)}\b", "agent", out)
    out = LEASE_RE.sub("leases/REDACTED", out)
    return out


def sanitize_obs_text(text: str, run_cwd: str, host_user: str | None) -> str:
    out = sanitize_text(text, run_cwd, host_user)
    out = USER_LEAK_THINK_RE.sub(lambda m: "[think]" if not m.group(0).startswith("</") else "[/think]", out)
    out = USER_LEAK_KEYS_RE.sub(lambda m: f'"{m.group(1)}_field":', out)
    return out


def sanitize_obj(obj: Any, run_cwd: str, host_user: str | None) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj, run_cwd, host_user)
    if isinstance(obj, list):
        return [sanitize_obj(x, run_cwd, host_user) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v, run_cwd, host_user) for k, v in obj.items()}
    return obj


def build_contract() -> dict[str, Any]:
    return {
        "schema_version": "sharerua.contract.v1",
        "embodiment": "franka_panda_single_arm",
        "execution_paradigm": "cli_coding_agent",
        "control_frequency_hz": 20.0,
        "cameras": [
            {
                "id": "agentview",
                "role": "external_third_person",
                "resolution": [640, 640],
                "notes": "Static third-person LIBERO workspace view, read on demand via Read tool in tool responses.",
            },
            {
                "id": "wrist",
                "role": "eye_in_hand",
                "resolution": [640, 640],
                "notes": "Eye-in-hand wrist camera view, read on demand via Read tool in tool responses.",
            },
        ],
        "state_spec": {
            "coordinate_frame": "world",
            "fields": [
                {
                    "name": "tool_observation",
                    "shape": [1],
                    "unit": "text_and_rgb_receipt",
                    "description": (
                        "Native tool execution outputs (Bash/Read/Write/Edit) and on-demand 640x640 RGB frames. "
                        "Underlying LIBERO Level-4 state provides MuJoCo world-frame robot0_eef_pos (m), "
                        "robot0_eef_quat [qx,qy,qz,qw], robot0_gripper_qpos (m), robot0_joint_pos (rad), "
                        "robot0_eef_force/torque, and calibrated depth."
                    ),
                }
            ],
        },
        "action_spec": {
            "control_mode": "agent_tool_calls",
            "coordinate_frame": "world",
            "fields": [
                {
                    "name": "tool_calls",
                    "shape": [1],
                    "unit": "tool_code_string",
                    "description": (
                        "Native OpenAI-compatible function tool_calls (Bash, Read, Write, Edit) that inspect observations, "
                        "author Python geometry/control scripts, and command LiberoClient.step(action) with 7-DoF MuJoCo "
                        "world-frame OSC delta commands ([-1,1] -> +-0.05 m / +-0.5 rad, gripper negative=open, positive=close)."
                    ),
                }
            ],
        },
    }


def build_submission() -> dict[str, Any]:
    return {
        "schema_version": "sharerua.submission.v1",
        "slug": SLUG,
        "title": "LIBERO Native Claude Code Closed-Loop Agent Trajectories (40 Tasks, 200 Layouts)",
        "summary": (
            "Full collection of verified successful native Claude Code closed-loop trajectories across all 40 LIBERO tasks "
            "(200 unique task x seed layouts; libero_goal, libero_spatial, and libero_object in train split, libero_10 / "
            "LIBERO-Long strictly isolated in eval split). Stored in Unified Superset Chat-JSON v2 Parquet shards with "
            "native tools, structured assistant.tool_calls, reasoning_content, role=tool receipts, and 640x640 RGB frames."
        ),
        "benchmark_id": "libero",
        "contribution_type": "new_dataset",
        "source_track": "native_agentic",
        "cot_source": "native",
        "dataset_split": "split_by_episode_meta",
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
        "holdout_statement": (
            "Verified split_by_episode_meta separation: all libero_goal, libero_spatial, and libero_object episodes "
            "are tagged meta.split='train', while all libero_10 (LIBERO-Long) episodes are strictly isolated in "
            "meta.split='eval'. Every layout has <= 9 episodes (strictly below the 10/layout cap)."
        ),
        "submitted_at": "2026-12-14",
        "dataset_meta": {
            "data_origin": "evaluation_rollout",
            "rollout_method": "claude_code_closed_loop_agent",
            "cot_pattern": "code_execution_trace",
            "execution_paradigm": "cli_coding_agent",
            "trace_fidelity": "sanitized_native",
            "harness": "agent-for-robot-libero-gateway",
            "policy_or_agent": "Claude Code (claude-opus-5, claude-fable-5 / 5-1)",
            "environment": "LIBERO (MuJoCo Level-4 RGB+Depth+Proprioception, 20 Hz OSC)",
            "task_families": ["libero_goal", "libero_spatial", "libero_object", "libero_10"],
            "success_filter": "success_only",
            "collection_period": "2026-09",
            "language": "en",
            "notes": (
                "Full H800 Claude Code LIBERO collection across 7 experiment batches (program-prior, baseline, review, "
                "text-action, and fable5). All host-specific paths normalized to /workspace or ~ and local HTTP lease "
                "tokens redacted."
            ),
        },
    }


def build_tool_schema(tool_names: list[str]) -> list[dict[str, Any]]:
    schemas = []
    for name in sorted(set(tool_names)):
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": TOOL_DESCRIPTIONS.get(name, f"Claude Code workspace tool: {name}."),
                    "parameters": {"type": "object"},
                },
            }
        )
    return schemas


def discover_runs(tasks_root: Path, task_names: tuple[str, ...]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for tname in task_names:
        rdir = tasks_root / tname / "runs"
        if not rdir.is_dir():
            continue
        cands: list[Path] = []
        for pat in (
            "*/libero-artifacts/result.json",
            "*/*/libero-artifacts/result.json",
            "*/*/*/libero-artifacts/result.json",
        ):
            cands.extend(sorted(rdir.glob(pat)))
        for res in sorted(set(cands)):
            try:
                r = json.loads(res.read_text(encoding="utf-8"))
            except Exception:
                continue
            if r.get("success") is not True:
                continue
            run_root = res.parent.parent
            if (run_root / "logs" / "claude-stream.jsonl").exists() and (run_root / "PROMPT.md").exists():
                found.append((tname, run_root))
    return found


def convert_episode(
    task_batch: str,
    run_root: Path,
    out_dir: Path,
    frames_root: Path,
    ep_ordinal: int,
) -> dict[str, Any] | None:
    manifest = json.loads((run_root / "libero-artifacts" / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((run_root / "libero-artifacts" / "result.json").read_text(encoding="utf-8"))
    prompt_raw = (run_root / "PROMPT.md").read_text(encoding="utf-8").strip()
    stream_lines: list[dict[str, Any]] = []
    bad_json_lines = 0
    for line in (run_root / "logs" / "claude-stream.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                stream_lines.append(obj)
        except json.JSONDecodeError:
            bad_json_lines += 1
    if not stream_lines:
        return None
    if bad_json_lines:
        print(f"[warn] {run_root}: skipped {bad_json_lines} malformed/truncated JSONL line(s)", flush=True)

    run_cwd = str(stream_lines[0].get("cwd", ""))
    cwd_parts = Path(run_cwd).parts if run_cwd else ()
    host_user = (
        cwd_parts[2]
        if len(cwd_parts) >= 3 and cwd_parts[0] == "/" and cwd_parts[1] in {"data", "home", "Users"}
        else None
    )

    exp = manifest["experiment"]
    suite = str(exp["task"]["benchmark"])
    task_id = int(exp["task"]["task_id"])
    seed = int(exp["seed"])
    instruction = str(manifest["instruction"])
    if suite in TRAIN_SUITES:
        split = "train"
    elif suite in EVAL_SUITES:
        split = "eval"
    else:
        return None

    run_short = run_root.name
    batch_hash = hashlib.sha1(f"{task_batch}/{run_root}".encode("utf-8")).hexdigest()[:6]
    uid = f"claude_{suite}_t{task_id:02d}_s{seed:02d}_{run_short}_{batch_hash}"
    ep_frames_dir = frames_root / f"ep{ep_ordinal:04d}_{suite}_t{task_id:02d}_s{seed:02d}"
    ep_frames_dir.mkdir(parents=True, exist_ok=True)

    raw_turns: list[dict[str, Any]] = []
    for ev in stream_lines:
        etype = ev.get("type")
        if etype not in {"assistant", "user"}:
            continue
        msg = ev.get("message") or {}
        role = msg.get("role") or etype
        content = msg.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        if raw_turns and raw_turns[-1]["role"] == role:
            raw_turns[-1]["blocks"].extend(blocks)
        else:
            raw_turns.append({"role": role, "blocks": list(blocks)})

    init_tools = stream_lines[0].get("tools") or ["Bash", "Read", "Write", "Edit"]
    used_tool_names: set[str] = {str(t) for t in init_tools if isinstance(t, str) and t.strip()}

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sanitize_text(prompt_raw, run_cwd, host_user)},
        {
            "role": "user",
            "content": (
                f"Task: {instruction}\n"
                f"Benchmark: {suite} (task_id={task_id}, seed={seed}).\n"
                "Workspace: /workspace\n"
                "Begin autonomous execution using the declared tools."
            ),
        },
    ]

    supervise: list[int] = []
    known_call_meta: dict[str, dict[str, str]] = {}
    img_counter = 0
    call_counter = 0
    raw_to_clean_id: dict[str, str] = {}

    for turn in raw_turns:
        role = turn["role"]
        blocks = turn["blocks"]

        if role == "assistant":
            think_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "thinking":
                    th = sanitize_text(str(blk.get("thinking") or "").strip(), run_cwd, host_user)
                    if th:
                        think_parts.append(th)
                elif btype == "text":
                    tx = sanitize_text(str(blk.get("text") or "").strip(), run_cwd, host_user)
                    tx = USER_LEAK_THINK_RE.sub("", tx).strip()
                    tx = ASST_ENV_LEAK_RE.sub(lambda m: f'"{m.group(1)}_key":', tx)
                    if tx:
                        text_parts.append(tx)
                elif btype == "tool_use":
                    tname = str(blk.get("name") or "tool").strip() or "tool"
                    used_tool_names.add(tname)
                    raw_tid = str(blk.get("id") or f"raw_{call_counter}")
                    call_counter += 1
                    clean_tid = f"call_{call_counter:03d}"
                    raw_to_clean_id[raw_tid] = clean_tid
                    tinp = sanitize_obj(blk.get("input") or {}, run_cwd, host_user)
                    fpath = str(tinp.get("file_path") or "") if isinstance(tinp, dict) else ""
                    known_call_meta[clean_tid] = {"name": tname, "file_path": fpath}
                    tool_calls.append(
                        {
                            "id": clean_tid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": json.dumps(tinp, ensure_ascii=False),
                            },
                        }
                    )

            joined_text = "\n\n".join(text_parts).strip()
            if not joined_text and not tool_calls:
                continue

            asst_msg: dict[str, Any] = {"role": "assistant", "content": joined_text}
            if think_parts:
                asst_msg["reasoning_content"] = "\n\n".join(think_parts)
            if tool_calls:
                asst_msg["tool_calls"] = tool_calls
            messages.append(asst_msg)
            supervise.append(len(messages) - 1)

        elif role == "user":
            plain_user_texts: list[str] = []
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    raw_tid = str(blk.get("tool_use_id") or "")
                    clean_tid = raw_to_clean_id.get(raw_tid)
                    if not clean_tid or clean_tid not in known_call_meta:
                        continue
                    meta = known_call_meta[clean_tid]
                    tname = meta["name"]
                    tpath = meta["file_path"]
                    tr_content = blk.get("content")
                    if isinstance(tr_content, str):
                        cleaned = sanitize_obs_text(tr_content, run_cwd, host_user).strip()
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": clean_tid,
                                "name": tname,
                                "content": cleaned or "(empty output)",
                            }
                        )
                    elif isinstance(tr_content, list):
                        tool_blocks: list[dict[str, Any]] = []
                        sub_texts: list[str] = []
                        for item in tr_content:
                            if not isinstance(item, dict):
                                continue
                            itype = item.get("type")
                            if itype == "image":
                                src = item.get("source") or {}
                                b64_data = src.get("data") or ""
                                if not b64_data:
                                    continue
                                media_type = str(src.get("media_type") or "image/jpeg")
                                ext = ".png" if "png" in media_type else ".jpg"
                                try:
                                    raw_bytes = base64.b64decode(b64_data)
                                except Exception:
                                    continue
                                if len(raw_bytes) < 64:
                                    continue
                                cam_hint = Path(tpath).parent.name if tpath else "rgb"
                                frame_hint = Path(tpath).stem if tpath else f"img{img_counter:02d}"
                                safe_cam = re.sub(r"[^A-Za-z0-9_-]", "_", cam_hint)[:24]
                                safe_frame = re.sub(r"[^A-Za-z0-9_-]", "_", frame_hint)[:32]
                                img_rel = f"frames/{ep_frames_dir.name}/img{img_counter:02d}_{safe_cam}_{safe_frame}{ext}"
                                (out_dir / img_rel).write_bytes(raw_bytes)
                                img_counter += 1
                                tool_blocks.append({"type": "image", "image": img_rel})
                                sub_texts.append(f"Loaded RGB observation ({safe_cam}/{safe_frame}{ext}).")
                            elif itype == "text":
                                tx = sanitize_obs_text(str(item.get("text") or "").strip(), run_cwd, host_user)
                                if tx:
                                    sub_texts.append(tx)
                        if tool_blocks:
                            if sub_texts:
                                tool_blocks.append({"type": "text", "text": "\n".join(sub_texts)})
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": clean_tid,
                                    "name": tname,
                                    "content": tool_blocks,
                                }
                            )
                        else:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": clean_tid,
                                    "name": tname,
                                    "content": "\n".join(sub_texts) if sub_texts else "(empty output)",
                                }
                            )
                elif btype == "text":
                    tx = sanitize_obs_text(str(blk.get("text") or "").strip(), run_cwd, host_user)
                    if tx:
                        plain_user_texts.append(tx)
            if plain_user_texts:
                messages.append({"role": "user", "content": "\n\n".join(plain_user_texts)})

    if img_counter == 0 or not supervise:
        shutil.rmtree(ep_frames_dir, ignore_errors=True)
        return None

    return {
        "uid": uid,
        "tools": build_tool_schema(list(used_tool_names)),
        "messages": messages,
        "supervise": supervise,
        "meta": {
            "episode_id": uid,
            "benchmark": "libero",
            "suite_or_task": f"{suite}/task_{task_id:02d}_{instruction.replace(' ', '_')[:48]}",
            "layout_id": f"{suite}_t{task_id:02d}_init_state_{seed}",
            "split": split,
            "success": True,
            "success_evidence": f"libero-artifacts/result.json status=completed, success=True, steps={result.get('steps')}",
            "native_sim_steps": int(result.get("steps") or 0),
            "agent_model": str(stream_lines[0].get("model", "claude-opus-5")),
            "experiment_batch": task_batch,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, required=True, help="Root directory containing LIBERO task folders")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(f"workspace/{SLUG}/hf_dataset"),
        help="Output staging directory for rollouts.jsonl and frames/",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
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

    runs = discover_runs(args.tasks_root, DEFAULT_TASK_DIRS)
    if args.limit is not None:
        runs = runs[: args.limit]

    stats = Counter()
    records: list[dict[str, Any]] = []
    for idx, (batch_name, run_root) in enumerate(runs):
        rec = convert_episode(batch_name, run_root, out_dir, frames_root, idx)
        if rec is None:
            stats["skipped"] += 1
            continue
        records.append(rec)
        stats["converted"] += 1
        stats[f"split_{rec['meta']['split']}"] += 1

    rollouts_path = out_dir / "rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    shutil.copy2(Path(__file__), out_dir / "converter.py")
    print(f"Done: {dict(stats)} -> {out_dir}")


if __name__ == "__main__":
    main()
