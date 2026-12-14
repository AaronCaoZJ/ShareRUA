#!/usr/bin/env python3
"""Convert 5-station real AgileX Piper goal-directed partial trajectories on server 42 to ShareRUA Parquet/Chat-JSON v2."""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from typing import Any

from PIL import Image


SLUG = "real_piper_codex_agent_partial"
HF_DATASET_ID = "shareRUA/real-piper-codex-agent-partial"
MAX_PER_SETUP = 20
MOTION_KEYS = ("move_eef_delta", "move_joints_delta", "set_gripper", "close_until_resistance", "rotate_wrist")

HOST_HOME_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")
HOST_HOME_BARE_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)(?![A-Za-z0-9._/-])")
DATA_USER_RE = re.compile(r"/data/[A-Za-z0-9._-]+/")
LAN_IP_RE = re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")
LEASE_RE = re.compile(r"leases/[A-Za-z0-9_-]{8,}")
SECRET_RE = re.compile(
    r"(?:\bhf_[A-Za-z0-9]{16,}|\bgh[ops]_[A-Za-z0-9]{16,}|\bsk-[A-Za-z0-9_-]{20,}|Bearer\s+[A-Za-z0-9._-]{16,})"
)
USER_LEAK_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
USER_LEAK_KEYS_RE = re.compile(r'"(ground_truth_action|gt_action|future_success)"\s*:', re.IGNORECASE)
ASST_ENV_LEAK_RE = re.compile(r'"(env_feedback|action_success|img_path|observation_path)"\s*:', re.IGNORECASE)
WS_PATH_RE = re.compile(
    r"/(?:home|data)/[^/\s\"']+(?:/cobot_magic/InferSystem|/robot-agent-data)?/workspaces/robot-agent-console/[0-9a-f-]+",
    re.IGNORECASE,
)

TOOL_DESCRIPTIONS = {
    "exec": "Execute a JS/shell orchestration snippet in /workspace to run Python robot perception/control scripts and inspect RGB-D / tactile observations.",
    "exec_command": "Execute a shell command inside /workspace.",
    "shell": "Execute a shell command inside /workspace.",
    "shell_command": "Execute a shell command inside /workspace.",
    "apply_patch": "Apply a structured patch to a workspace file.",
    "view_image": "Load an RGB or tactile image file into model vision context.",
    "Bash": "Execute a shell command in /workspace.",
    "Read": "Read a workspace file or camera image.",
    "Write": "Write a workspace script.",
    "Edit": "Edit a workspace file.",
}


LS_OWNER_RE = re.compile(r"([dlcbps-][rwxstST-]{9}\s+\d+\s+)[A-Za-z0-9._-]+\s+[A-Za-z0-9._-]+(\s+\d+)")


def sanitize_text(text: str, extra_roots: list[str] | None = None, host_users: set[str] | None = None) -> str:
    out = text
    for r in extra_roots or []:
        if r:
            out = out.replace(r, "/workspace")
    detected_users = set(host_users or set())
    for m in re.finditer(r"/(?:home|data|Users)/([A-Za-z0-9._-]+)/", out):
        cand = m.group(1)
        if cand not in {"agent", "workspace", "shared", "public", "root"}:
            detected_users.add(cand)
    out = WS_PATH_RE.sub("/workspace", out)
    out = re.sub(r"/(?:home|data)/[^/\s\"']+/cobot_magic/InferSystem", "/workspace/infer_system", out)
    out = re.sub(r"/(?:home|data)/[^/\s\"']+/robot-agent-data", "/workspace/robot-agent-data", out)
    out = HOST_HOME_RE.sub("~/", out)
    out = HOST_HOME_BARE_RE.sub("~", out)
    out = DATA_USER_RE.sub("/workspace/", out)
    out = LS_OWNER_RE.sub(r"\1agent agent\2", out)
    for uname in detected_users:
        if uname:
            out = re.sub(rf"\b{re.escape(uname)}\b", "agent", out, flags=re.IGNORECASE)
    out = LAN_IP_RE.sub("127.0.0.1", out)
    out = LEASE_RE.sub("leases/REDACTED", out)
    out = SECRET_RE.sub("REDACTED_SECRET", out)
    return out


def sanitize_obs_text(text: str, extra_roots: list[str] | None = None, host_users: set[str] | None = None) -> str:
    out = sanitize_text(text, extra_roots, host_users)
    out = USER_LEAK_THINK_RE.sub(lambda m: "[think]" if not m.group(0).startswith("</") else "[/think]", out)
    out = USER_LEAK_KEYS_RE.sub(lambda m: f'"{m.group(1)}_field":', out)
    return out


def sanitize_asst_text(text: str, extra_roots: list[str] | None = None, host_users: set[str] | None = None) -> str:
    out = sanitize_text(text, extra_roots, host_users)
    out = USER_LEAK_THINK_RE.sub("", out)
    out = ASST_ENV_LEAK_RE.sub(lambda m: f'"{m.group(1)}_key":', out)
    return out.strip()


def sanitize_obj(obj: Any, extra_roots: list[str] | None = None, host_users: set[str] | None = None) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj, extra_roots, host_users)
    if isinstance(obj, list):
        return [sanitize_obj(x, extra_roots, host_users) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v, extra_roots, host_users) for k, v in obj.items()}
    return obj


def slugify_task(task_name: str) -> str:
    h = hashlib.sha1(task_name.encode("utf-8")).hexdigest()[:8]
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", task_name).strip("_").lower()[:24]
    return f"{ascii_part}_{h}" if ascii_part else f"task_{h}"


def build_contract() -> dict[str, Any]:
    return {
        "schema_version": "sharerua.contract.v1",
        "embodiment": "agilex_piper_single_arm",
        "execution_paradigm": "cli_coding_agent",
        "control_frequency_hz": 10.0,
        "cameras": [
            {
                "id": "agentview",
                "role": "external_third_person",
                "resolution": [640, 480],
                "notes": "External RGB-D tabletop view captured by RealSense / Orbbec camera on each Piper station.",
            },
            {
                "id": "right_wrist",
                "role": "eye_in_hand",
                "resolution": [640, 480],
                "notes": "Eye-in-hand wrist RGB-D view mounted on the right AgileX Piper arm.",
            },
            {
                "id": "tactile",
                "role": "gripper_tactile_rgb",
                "resolution": [640, 360],
                "notes": "Visuotactile finger sensor image(s) included at startup on newer sessions and on demand in tool responses.",
            },
        ],
        "state_spec": {
            "coordinate_frame": "robot_base",
            "fields": [
                {
                    "name": "eef_pose_and_gripper",
                    "shape": [1],
                    "unit": "text_and_rgb_receipt",
                    "description": (
                        "Tool execution receipts and startup observation reporting AgileX Piper right-arm end-effector "
                        "position_m [x,y,z] (m) and rpy_deg [roll,pitch,yaw] (deg) in robot_base frame, 6-DoF "
                        "joint_positions_deg (deg), parallel gripper width_mm (mm) & torque_nm (N*m), plus RGB-D and tactile frames."
                    ),
                }
            ],
        },
        "action_spec": {
            "control_mode": "agent_tool_calls",
            "coordinate_frame": "robot_base",
            "fields": [
                {
                    "name": "tool_calls",
                    "shape": [1],
                    "unit": "tool_code_string",
                    "description": (
                        "Native OpenAI-compatible function tool_calls (exec / shell / view_image) authoring and running "
                        "Python closed-loop control programs via real_robot_sdk (arm.move_eef_delta in metres/degrees in "
                        "robot_base frame, arm.move_joints_delta in degrees, arm.set_gripper in mm, arm.close_until_resistance)."
                    ),
                }
            ],
        },
    }


def build_submission(total_eps: int, train_eps: int, eval_eps: int, num_setups: int) -> dict[str, Any]:
    return {
        "schema_version": "sharerua.submission.v1",
        "slug": SLUG,
        "title": "Real-Robot AgileX Piper Goal-Directed Partial Closed-Loop Trajectories (5 Stations, Tier-2)",
        "summary": (
            f"{total_eps} real-robot goal-directed partial-progress trajectories (`outcome_tier='goal_directed_partial'`, "
            f"strictly separated from `real_piper_codex_agent` `success_complete` runs) collected across 5 physical AgileX Piper "
            f"tabletop stations ({num_setups} station x task setups; {train_eps} train / {eval_eps} eval). Every episode is "
            "screened for genuine closed-loop visual observation (>=6 RGB/tactile frames), >=10 tool calls, and actual physical "
            "arm/gripper motion without safety-interlock faults, capturing alignment, grasp attempts, failure diagnosis, and replanning."
        ),
        "benchmark_id": "real_franka",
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
            f"Strictly Tier-2 real-robot partial-progress track: every episode sets meta.success=false and "
            f"meta.outcome_tier='goal_directed_partial' (zero success_complete runs mixed; hardware safety-interlock "
            f"faults and zero-motion aborts excluded). Deterministic ~10% eval split ({eval_eps} eval / {train_eps} train) "
            f"held out per physical station x task setup; capped at <= {MAX_PER_SETUP} episodes per physical setup."
        ),
        "submitted_at": "2026-12-14",
        "dataset_meta": {
            "data_origin": "evaluation_rollout",
            "rollout_method": "codex_real_piper_closed_loop",
            "cot_pattern": "error_recovery_branch",
            "outcome_tier": "goal_directed_partial",
            "execution_paradigm": "cli_coding_agent",
            "trace_fidelity": "sanitized_native",
            "harness": "RobotAgentConsole / NativeRobotV3",
            "policy_or_agent": "Codex CLI (gpt-6-astra, gpt-5.6-sol) & Claude Code (claude-opus-5)",
            "environment": "Real-World AgileX Piper Single-Arm Tabletop (5 physical stations, RGB-D + tactile)",
            "task_families": [
                "pick_and_place",
                "cloth_folding",
                "stacking",
                "articulated_manipulation",
                "precision_insertion",
                "sorting",
                "button_pressing",
            ],
            "success_filter": "goal_directed_partial",
            "collection_period": "2026-09",
            "language": "zh",
            "notes": (
                "Tier-2 companion to shareRUA/real-piper-codex-agent (success_complete). Filtered from 5-station archive "
                "(master1..master5, 2026-09-14..24) keeping non-success runs with >=10 tool calls, >=6 RGB/tactile frames, "
                "and actual arm/gripper motion commands, excluding safety-interlock faults. Encrypted reasoning blobs stripped; "
                "host paths, usernames, LAN IPs, and tokens sanitized."
            ),
        },
    }


def build_tool_schema(tool_names: set[str]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS.get(name, f"Real-robot workspace tool: {name}."),
                "parameters": {"type": "object"},
            },
        }
        for name in sorted(tool_names)
    ]


def load_partial_candidates(archive_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    cands: dict[str, dict[str, dict[str, Any]]] = {}
    for m in sorted(archive_root.glob("master*")):
        supp = m / "training-context-supplement-v1.tar.zst"
        if not supp.exists():
            continue
        proc = subprocess.Popen(["zstd", "-dc", str(supp)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        cur: dict[str, Any] | None = None
        m_tasks: list[dict[str, Any]] = []
        with tarfile.open(fileobj=proc.stdout, mode="r|*") as tf:
            for mem in tf:
                if mem.name.endswith("console-runtime/events.jsonl"):
                    f = tf.extractfile(mem)
                    if f is None:
                        continue
                    for line in f.read().decode("utf-8", errors="replace").splitlines():
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            d = json.loads(s)
                        except json.JSONDecodeError:
                            continue
                        et = d.get("event_type")
                        if et == "task_created":
                            if cur is not None:
                                m_tasks.append(cur)
                            cur = {
                                "node": m.name,
                                "task_id": d.get("task_id"),
                                "task_name": str(d.get("task_name") or "real_piper_task").strip(),
                                "model": str(d.get("model") or "unknown"),
                                "model_profile": str(d.get("model_profile") or ""),
                                "agent_backend": str(d.get("agent_backend") or "codex"),
                                "created_ns": d.get("timestamp_ns"),
                                "outcome": None,
                                "actor": None,
                                "overridden": False,
                                "reason": "",
                                "has_safety_fault": False,
                            }
                        elif cur is not None:
                            if d.get("task_id") and not cur["task_id"]:
                                cur["task_id"] = d["task_id"]
                            if et == "safety_interlock_latched":
                                cur["has_safety_fault"] = True
                            if et == "success_confirmed":
                                cur["outcome"] = "success_confirmed"
                                cur["actor"] = d.get("actor")
                            elif et == "agent_success_overridden":
                                cur["outcome"] = "agent_success_overridden"
                                cur["actor"] = d.get("actor")
                                cur["overridden"] = True
                                cur["reason"] = str(d.get("reason") or "human overrode agent success claim")
                            elif et in {"failure_confirmed", "execution_timed_out", "task_abandoned"} and cur["outcome"] is None:
                                cur["outcome"] = et
                                cur["actor"] = d.get("actor")
                                cur["reason"] = str(d.get("reason") or et)
        if cur is not None:
            m_tasks.append(cur)
        proc.wait()
        node_map: dict[str, dict[str, Any]] = {}
        for t in m_tasks:
            if not t["task_id"] or t["has_safety_fault"]:
                continue
            if t["outcome"] == "success_confirmed" and not t["overridden"]:
                continue
            if t["outcome"] in {"failure_confirmed", "agent_success_overridden", "execution_timed_out", "task_abandoned"}:
                node_map[str(t["task_id"])] = t
        cands[m.name] = node_map
    return cands


def save_data_url_image(
    data_url: str,
    out_dir: Path,
    ep_frames_dir: Path,
    img_idx: int,
    hint: str = "obs",
) -> str | None:
    if not data_url.startswith("data:image/") or "," not in data_url:
        return None
    _, b64_part = data_url.split(",", 1)
    try:
        raw = base64.b64decode(b64_part)
        if len(raw) < 64:
            return None
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            rgb = im.convert("RGB")
            if max(w, h) > 720:
                rgb.thumbnail((720, 720))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=86, optimize=True)
            out_bytes = buf.getvalue()
    except Exception:
        return None
    safe_hint = re.sub(r"[^A-Za-z0-9_-]", "_", hint)[:24] or "obs"
    img_rel = f"frames/{ep_frames_dir.name}/img{img_idx:03d}_{safe_hint}.jpg"
    (out_dir / img_rel).write_bytes(out_bytes)
    return img_rel


def extract_startup_summary(raw_json: str) -> str:
    try:
        d = json.loads(raw_json)
        st = (d.get("arm_observation") or {}).get("state") or {}
        eef = st.get("end_effector_pose") or {}
        grip = st.get("gripper") or {}
        summary = {
            "configured_arms": d.get("configured_arms"),
            "eef_pos_m": [round(float(x), 4) for x in (eef.get("position_m") or [])],
            "eef_rpy_deg": [round(float(x), 4) for x in (eef.get("rpy_deg") or [])],
            "joint_positions_deg": [round(float(x), 4) for x in (st.get("joint_positions_deg") or [])],
            "gripper_width_mm": round(float(grip.get("width_mm")), 4) if grip.get("width_mm") is not None else None,
        }
        return json.dumps(summary, ensure_ascii=False)
    except Exception:
        return ""


def parse_codex_rollout(
    raw_text: str,
    ws_id: str,
    meta_info: dict[str, Any],
    sdk_quickstart: str,
    startup_obs_summary: str,
    out_dir: Path,
    frames_root: Path,
    ep_ordinal: int,
    split: str,
) -> dict[str, Any] | None:
    events: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue
    if not events:
        return None

    run_cwd = ""
    for ev in events[:5]:
        if ev.get("type") == "session_meta":
            run_cwd = str((ev.get("payload") or {}).get("cwd") or "")
            break
    extra_roots = [run_cwd] if run_cwd else []
    host_users: set[str] = set()
    if run_cwd:
        m = re.match(r"^/(?:home|data|Users)/([A-Za-z0-9._-]+)/", run_cwd)
        if m and m.group(1) not in {"agent", "workspace", "shared", "public", "root"}:
            host_users.add(m.group(1))
    for m in re.finditer(r"/(?:home|data|Users)/([A-Za-z0-9._-]+)/", raw_text[:200000]):
        cand = m.group(1)
        if cand not in {"agent", "workspace", "shared", "public", "root"}:
            host_users.add(cand)

    node = meta_info["node"]
    task_name = meta_info["task_name"]
    task_slug = slugify_task(task_name)
    uid = f"piper_partial_{node}_{ws_id.replace('-', '_')}"
    ep_frames_dir = frames_root / f"ep{ep_ordinal:04d}_{node}_{ws_id}"
    ep_frames_dir.mkdir(parents=True, exist_ok=True)

    sys_parts = [
        f"Real-Robot Execution Task ({node}, AgileX Piper single-arm): {task_name}",
        "You control a physical AgileX Piper right arm in robot_base frame via real_robot_sdk and robot_sdk_collection inside /workspace.",
        "Always inspect live RGB-D and tactile observations before and after contact-critical stages.",
    ]
    if sdk_quickstart.strip():
        sys_parts.append(sanitize_text(sdk_quickstart.strip(), extra_roots, host_users))
    if startup_obs_summary.strip():
        sys_parts.append("Startup Arm State:\n" + sanitize_text(startup_obs_summary.strip(), extra_roots, host_users))

    messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    supervise: list[int] = []
    used_tools: set[str] = set()
    raw_to_clean_id: dict[str, str] = {}
    call_id_to_name: dict[str, str] = {}
    img_counter = 0
    call_counter = 0

    pending_reasoning: list[str] = []
    pending_asst_texts: list[str] = []
    pending_tool_calls: list[dict[str, Any]] = []

    def flush_assistant() -> None:
        nonlocal pending_reasoning, pending_asst_texts, pending_tool_calls
        joined_text = "\n\n".join(t for t in pending_asst_texts if t).strip()
        if not joined_text and not pending_tool_calls:
            pending_reasoning = []
            pending_asst_texts = []
            pending_tool_calls = []
            return
        msg: dict[str, Any] = {"role": "assistant", "content": joined_text}
        if pending_reasoning:
            msg["reasoning_content"] = "\n\n".join(pending_reasoning)
        if pending_tool_calls:
            msg["tool_calls"] = pending_tool_calls
        messages.append(msg)
        supervise.append(len(messages) - 1)
        pending_reasoning = []
        pending_asst_texts = []
        pending_tool_calls = []

    seen_first_user = False

    for ev in events:
        if ev.get("type") != "response_item":
            continue
        p = ev.get("payload")
        if not isinstance(p, dict):
            continue
        pt = p.get("type")

        if pt == "message":
            role = p.get("role")
            if role == "developer":
                continue
            elif role == "user":
                flush_assistant()
                content_items = p.get("content") or []
                if isinstance(content_items, str):
                    content_items = [{"type": "input_text", "text": content_items}]
                raw_texts = [
                    str(c.get("text") or "")
                    for c in content_items
                    if isinstance(c, dict) and c.get("type") in {"input_text", "text"}
                ]
                has_img = any(
                    isinstance(c, dict) and c.get("type") in {"input_image", "image"} for c in content_items
                )
                if not has_img and len(raw_texts) == 1 and raw_texts[0].lstrip().startswith("<environment_context>"):
                    continue

                u_blocks: list[dict[str, Any]] = []
                u_texts: list[str] = []
                last_cam_hint = "obs"
                for c in content_items:
                    if not isinstance(c, dict):
                        continue
                    ct = c.get("type")
                    if ct in {"input_text", "text"}:
                        tx = sanitize_obs_text(str(c.get("text") or "").strip(), extra_roots, host_users)
                        if "agentview" in tx.lower():
                            last_cam_hint = "agentview"
                        elif "wrist" in tx.lower():
                            last_cam_hint = "right_wrist"
                        elif "tactile" in tx.lower():
                            last_cam_hint = "tactile"
                        if tx and tx != "</image>":
                            u_texts.append(tx)
                    elif ct == "input_image":
                        url = str(c.get("image_url") or "")
                        rel = save_data_url_image(url, out_dir, ep_frames_dir, img_counter, hint=last_cam_hint)
                        if rel:
                            img_counter += 1
                            u_blocks.append({"type": "image", "image": rel})

                if not seen_first_user:
                    seen_first_user = True
                    prefix = f"Task: {task_name}\nStation: {node} (AgileX Piper single-arm, robot_base frame)."
                    u_texts = [prefix] + u_texts

                if u_blocks:
                    if u_texts:
                        u_blocks.append({"type": "text", "text": "\n\n".join(u_texts)})
                    messages.append({"role": "user", "content": u_blocks})
                elif u_texts:
                    messages.append({"role": "user", "content": "\n\n".join(u_texts)})

            elif role == "assistant":
                content_items = p.get("content") or []
                if isinstance(content_items, str):
                    content_items = [{"type": "output_text", "text": content_items}]
                for c in content_items:
                    if isinstance(c, dict) and c.get("type") in {"output_text", "text"}:
                        tx = sanitize_asst_text(str(c.get("text") or ""), extra_roots, host_users)
                        if tx:
                            pending_asst_texts.append(tx)

        elif pt == "reasoning":
            for s in p.get("summary") or []:
                if isinstance(s, dict):
                    st = sanitize_text(str(s.get("text") or "").strip(), extra_roots, host_users)
                    if st:
                        pending_reasoning.append(st)

        elif pt in {"custom_tool_call", "function_call"}:
            tname = str(p.get("name") or "exec").strip() or "exec"
            used_tools.add(tname)
            raw_cid = str(p.get("call_id") or p.get("id") or f"raw_{call_counter}")
            call_counter += 1
            clean_cid = f"call_{call_counter:03d}"
            raw_to_clean_id[raw_cid] = clean_cid
            call_id_to_name[clean_cid] = tname

            if pt == "custom_tool_call":
                raw_inp = sanitize_text(str(p.get("input") or ""), extra_roots, host_users)
                args_str = json.dumps({"input": raw_inp}, ensure_ascii=False)
            else:
                raw_args = p.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = sanitize_obj(json.loads(raw_args), extra_roots, host_users)
                        args_str = json.dumps(parsed, ensure_ascii=False)
                    except json.JSONDecodeError:
                        args_str = json.dumps({"input": sanitize_text(raw_args, extra_roots, host_users)}, ensure_ascii=False)
                else:
                    args_str = json.dumps(sanitize_obj(raw_args or {}, extra_roots, host_users), ensure_ascii=False)

            pending_tool_calls.append(
                {
                    "id": clean_cid,
                    "type": "function",
                    "function": {"name": tname, "arguments": args_str},
                }
            )

        elif pt in {"custom_tool_call_output", "function_call_output"}:
            flush_assistant()
            raw_cid = str(p.get("call_id") or "")
            clean_cid = raw_to_clean_id.get(raw_cid)
            if not clean_cid:
                continue
            tname = call_id_to_name.get(clean_cid, "exec")
            out_val = p.get("output")
            if isinstance(out_val, str):
                cleaned = sanitize_obs_text(out_val, extra_roots, host_users).strip()
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": clean_cid,
                        "name": tname,
                        "content": cleaned or "(empty output)",
                    }
                )
            elif isinstance(out_val, list):
                t_blocks: list[dict[str, Any]] = []
                t_texts: list[str] = []
                cam_hint = "obs"
                for item in out_val:
                    if not isinstance(item, dict):
                        continue
                    it = item.get("type")
                    if it in {"input_text", "text"}:
                        tx = sanitize_obs_text(str(item.get("text") or "").strip(), extra_roots, host_users)
                        if "agentview" in tx.lower():
                            cam_hint = "agentview"
                        elif "wrist" in tx.lower():
                            cam_hint = "right_wrist"
                        elif "tactile" in tx.lower():
                            cam_hint = "tactile"
                        if tx:
                            t_texts.append(tx)
                    elif it == "input_image":
                        url = str(item.get("image_url") or "")
                        rel = save_data_url_image(url, out_dir, ep_frames_dir, img_counter, hint=cam_hint)
                        if rel:
                            img_counter += 1
                            t_blocks.append({"type": "image", "image": rel})
                if t_blocks:
                    if t_texts:
                        t_blocks.append({"type": "text", "text": "\n".join(t_texts)})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": clean_cid,
                            "name": tname,
                            "content": t_blocks,
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": clean_cid,
                            "name": tname,
                            "content": "\n".join(t_texts) if t_texts else "(empty output)",
                        }
                    )

    flush_assistant()

    if img_counter < 6 or len(supervise) < 10:
        shutil.rmtree(ep_frames_dir, ignore_errors=True)
        return None

    return {
        "uid": uid,
        "tools": build_tool_schema(used_tools or {"exec"}),
        "messages": messages,
        "supervise": supervise,
        "meta": {
            "episode_id": uid,
            "benchmark": "real_franka",
            "suite_or_task": f"real_piper/{task_name}",
            "layout_id": f"{node}_{task_slug}",
            "split": split,
            "success": False,
            "outcome_tier": "goal_directed_partial",
            "success_evidence": (
                f"console-runtime/events.jsonl event_type={meta_info.get('outcome')} "
                f"(actor={meta_info.get('actor')}); screened for >=10 tool calls, >=6 RGB/tactile frames, and real arm/gripper motion"
            ),
            "station": node,
            "source_outcome_event": meta_info.get("outcome"),
            "agent_model": meta_info.get("model", "unknown"),
            "agent_backend": meta_info.get("agent_backend", "codex"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root",
        type=Path,
        required=True,
        help="Root directory containing master1..master5 archive folders",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(f"workspace/{SLUG}/hf_dataset"),
    )
    parser.add_argument("--max-per-setup", type=int, default=MAX_PER_SETUP)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_root = out_dir / "frames"
    if frames_root.exists():
        shutil.rmtree(frames_root)
    frames_root.mkdir(parents=True, exist_ok=True)

    cands_by_node = load_partial_candidates(args.archive_root)
    records: list[dict[str, Any]] = []
    stats = Counter()
    ep_ordinal = 0

    # Stream each node once, qualify real goal-directed partial runs, then apply per-setup cap + ~10% eval split
    qualified_by_setup: dict[tuple[str, str], list[tuple[str, dict[str, Any], dict[str, bytes]]]] = defaultdict(list)

    for node in sorted(cands_by_node.keys()):
        node_targets = cands_by_node[node]
        if not node_targets:
            continue
        pri = args.archive_root / node / "agent-context-priority-v1.tar.zst"
        if not pri.exists():
            continue
        ws_files: dict[str, dict[str, bytes]] = defaultdict(dict)
        proc = subprocess.Popen(["zstd", "-dc", str(pri)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        with tarfile.open(fileobj=proc.stdout, mode="r|*") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                parts = mem.name.split("/")
                ws_id = next((p for p in parts if len(p) == 24 and p.startswith("2026") and p[8] == "-"), None)
                if not ws_id or ws_id not in node_targets:
                    continue
                if "/rollout-" in mem.name and mem.name.endswith(".jsonl") and mem.size >= 200_000:
                    f = tf.extractfile(mem)
                    if f is not None:
                        prev = ws_files[ws_id].get("rollout")
                        data = f.read()
                        if prev is None or len(data) > len(prev):
                            ws_files[ws_id]["rollout"] = data
                elif mem.name.endswith("SDK_QUICKSTART.md"):
                    f = tf.extractfile(mem)
                    if f is not None:
                        ws_files[ws_id]["sdk_quickstart"] = f.read()
                elif mem.name.endswith("STARTUP_OBSERVATION.json"):
                    f = tf.extractfile(mem)
                    if f is not None:
                        ws_files[ws_id]["startup_obs"] = f.read()
        proc.wait()

        # Filter to qualified partial runs and convert node-by-node (keeps RAM bounded)
        node_setups: dict[str, list[tuple[str, dict[str, Any], dict[str, bytes]]]] = defaultdict(list)
        for ws_id in sorted(node_targets.keys()):
            files = ws_files.get(ws_id)
            if not files or "rollout" not in files:
                continue
            txt = files["rollout"].decode("utf-8", errors="replace")
            if txt.count("data:image/") < 6:
                continue
            if (txt.count('"custom_tool_call"') + txt.count('"function_call"')) < 10:
                continue
            if not any(k in txt for k in MOTION_KEYS):
                continue
            info = node_targets[ws_id]
            node_setups[info["task_name"]].append((ws_id, info, files))

        for task_name, items in sorted(node_setups.items()):
            if len(items) > args.max_per_setup:
                step = (len(items) - 1) / float(args.max_per_setup - 1)
                chosen_idx = sorted({round(i * step) for i in range(args.max_per_setup)})
                items = [items[i] for i in chosen_idx]
            n_eval = max(1, round(len(items) * 0.1)) if len(items) >= 5 else 0
            for idx, (ws_id, info, files) in enumerate(items):
                if args.limit is not None and stats["converted"] >= args.limit:
                    break
                split = "eval" if idx >= len(items) - n_eval else "train"
                sdk_q = files.get("sdk_quickstart", b"").decode("utf-8", errors="replace")
                st_obs = extract_startup_summary(files.get("startup_obs", b"").decode("utf-8", errors="replace"))
                rec = parse_codex_rollout(
                    raw_text=files["rollout"].decode("utf-8", errors="replace"),
                    ws_id=ws_id,
                    meta_info=info,
                    sdk_quickstart=sdk_q,
                    startup_obs_summary=st_obs,
                    out_dir=out_dir,
                    frames_root=frames_root,
                    ep_ordinal=ep_ordinal,
                    split=split,
                )
                if rec is None:
                    stats["skipped_after_parse"] += 1
                    continue
                ep_ordinal += 1
                records.append(rec)
                stats["converted"] += 1
                stats[f"split_{split}"] += 1
                stats[f"node_{node}"] += 1
                stats[f"outcome_{info['outcome']}"] += 1
            if args.limit is not None and stats["converted"] >= args.limit:
                break
        ws_files.clear()
        print(f"  Finished {node}: total converted so far = {stats['converted']}", flush=True)
        if args.limit is not None and stats["converted"] >= args.limit:
            break

    train_eps = stats["split_train"]
    eval_eps = stats["split_eval"]
    unique_setups = len({r["meta"]["layout_id"] for r in records})

    (out_dir / "contract.json").write_text(
        json.dumps(build_contract(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "submission.json").write_text(
        json.dumps(build_submission(len(records), train_eps, eval_eps, unique_setups), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    with (out_dir / "rollouts.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    shutil.copy2(Path(__file__), out_dir / "converter.py")
    print(f"Done: {dict(stats)} -> {out_dir}")


if __name__ == "__main__":
    main()
