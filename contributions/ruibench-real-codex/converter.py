#!/usr/bin/env python3
"""aaroncaozj/ruibench-real-video runs -> ShareRUA rollouts.jsonl + frames/ (one agent per call).

Each run folder holds the agent's own session log: Claude Code's stream-json (`agent.jsonl`) or Codex's
rollout (`codex-rollout.jsonl`).  One run becomes one row:
  * the RUIBench prompt (`prompt.txt`) is the first user message;
  * each model reply becomes an assistant message: its visible text as content, its MCP calls as
    tool_calls (RUIKit's own tool names, without the client's `mcp__ruibench__` prefix); encrypted or
    empty reasoning is not visible and is dropped;
  * each MCP result becomes a tool message, its pictures decoded from the log (what the model saw)
    and stored as JPEG;
  * `tools` is the ruibench server's tool list for that interface, as Codex's rollout records it
    (Claude Code does not log tool schemas; both agents talked to the same RUIKit v2.5.1 server, and
    the tool names are checked to agree).
The operator judged every real run at the robot (`result.json` -> verdict); `session.success` is
always false on the real robot, which has no scorer.  Failed runs are kept as `goal_directed_partial`,
except the ones in EXCLUDED, left out on review.

    python3 converter.py --src <download of the dataset> --agent claude-code --out <staging>
(needs, per run: prompt.txt, result.json, agent.jsonl or codex-rollout.jsonl, and for failed runs the
robot log <run>.episode.jsonl; Codex's rollouts of every interface supply the tool schemas)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
from pathlib import Path

AGENTS = {"claude-code": "claude-code-claude-opus-5-5@measured", "codex": "codex-gpt-6-astra@measured"}
SUITES = {"WK": "world_knowledge", "CL": "in_context_learning", "DS": "discovery", "DI": "dynamic_interaction",
          "CR": "contact_rich"}
SOURCE = "aaroncaozj/ruibench-real-video"
PREFIX = "mcp__ruibench__"
LABEL = re.compile(r"^\[([^\]]+)\] (\S+) (\d+)x(\d+)$")
HOME = re.compile(r"/home/[A-Za-z0-9_.-]+/")
# failed runs left out on review (12-26): no or too little evidence of goal-directed progress
EXCLUDED = {
    'domino_run/runs/claude-code-claude-opus-5-5@measured/WK3_easy_s15_rui.code-point-v1+aids':
        'robot log: no grasp; no agent summary; operator: yellow block fell (too little evidence of goal-directed progress; left out on review, 12-26)',
    'domino_run/runs/claude-code-claude-opus-5-5@measured/WK3_easy_s15_rui.step-v1+aids':
        'robot log: no grasp; agent: none of the blocks ended up standing',
    'domino_run/runs/codex-gpt-6-astra@measured/WK3_easy_s15_rui.code-step-v1+aids':
        'robot log: no grasp; no agent summary; operator: yellow block fell (too little evidence of goal-directed progress; left out on review, 12-26)',
    'domino_run/runs/codex-gpt-6-astra@measured/WK3_easy_s15_rui.free-v1':
        'operator: wrong plan and wrong direction; agent knocked the chain over backward',
    'shape_sorter/runs/claude-code-claude-opus-5-5@measured/CR1_easy_s15_rui.code-joint-v1+aids':
        'operator stopped the run for safety; robot log: 1 grasp, nothing inserted (too little evidence of goal-directed progress; left out on review, 12-26)',
    'simon_says/runs/claude-code-claude-opus-5-5@measured/DI4_easy_s15_rui.code-delta-v1+aids':
        'agent: never touched the race car; operator: failed even the doll call (too little evidence of goal-directed progress; left out on review, 12-26)',
    'simon_says/runs/claude-code-claude-opus-5-5@measured/DI4_easy_s15_rui.code-step-v1+aids':
        'agent: missed the first call; operator: failed even the doll call (too little evidence of goal-directed progress; left out on review, 12-26)',
    'simon_says/runs/claude-code-claude-opus-5-5@measured/DI4_easy_s15_rui.step-v1+aids':
        'agent: tapped no toy for any of the three calls in time',
    'simon_says/runs/codex-gpt-6-astra@measured/DI4_easy_s15_rui.code-step-v1+aids':
        'operator: failed within one call; agent: call expired before contact',
    'simon_says/runs/codex-gpt-6-astra@measured/DI4_easy_s15_rui.step-v1+aids':
        'operator: failed within the first call; agent missed the race-car deadline',
}
# the rerun of 11-22 had the dark-green distractor plank left off the mat (ROLLOUTLIST.md, C1082)
LAYOUT_EXCEPTIONS = {("CL3", "claude-code", "joint"): "real_CL3_easy_s15_without_distractor_plank"}


HELD = 0.004   # fingers commanded closed and settled wider than this: something is between them


def grasps_from_log(run: Path):
    """(grasps holding an object, releases of one) from the robot log's gripper trace."""
    log = json.loads(next(run.glob("*.episode.jsonl")).read_text())
    grasps = releases = 0
    closed, width = False, None
    for s in log["trajectory"]:
        a = next(iter(s["arms"].values()))
        if a["gripper"] >= 0.5:
            closed = True
            width = a["opening"] if a["opening"] is not None else width
        elif closed:
            if width is not None and width > HELD:
                grasps += 1
                releases += 1
            closed = False
    if closed and width is not None and width > HELD:
        grasps += 1
    return grasps, releases


def sanitize(text: str) -> str:
    return HOME.sub("~/", text)


def rolloutlist(path: Path):
    rows, task = {}, None
    for line in path.open():
        m = re.match(r"## (.+?) — `(\w+)/`", line)
        if m:
            task = m.group(2)
        m = re.match(r"\*\*Criterion\*\*: (.+)", line)
        if m and task:
            rows[(task, "criterion")] = m.group(1).strip()
        if line.startswith("| **C"):
            c = [x.strip() for x in line.split("|")[1:-1]]
            agent = "claude-code" if c[2] == "Claude Code" else "codex"
            rows[(task, agent, c[3].strip("`"))] = {"clip": re.search(r"C\d+", c[0]).group(0), "result": c[4],
                                                     "score": c[5], "comment": c[6]}
    return rows


class Frames:
    """Decode the pictures of one run to JPEG under frames/<uid>/."""

    def __init__(self, out: Path, uid: str, quality: int):
        self.out, self.uid, self.quality, self.n = out, uid, quality, 0

    def save(self, b64: str, label: str | None) -> str:
        from PIL import Image
        self.n += 1
        name = f"{self.n:03d}" + (f"_{re.sub(r'[^A-Za-z0-9_.-]+', '-', label)}" if label else "")
        rel = f"frames/{self.uid}/{name}.jpg"
        (self.out / rel).parent.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
            im.convert("RGB").save(self.out / rel, "JPEG", quality=self.quality, optimize=True)
        return rel


def _label(blocks, i, text_key):
    nxt = blocks[i + 1] if i + 1 < len(blocks) else None
    if nxt and isinstance(nxt.get(text_key), str):
        m = LABEL.match(nxt[text_key].strip())
        if m:
            return m.group(1)
    return None


def _strip(name: str) -> str:
    return name[len(PREFIX):] if name.startswith(PREFIX) else name


# ---------------------------------------------------------------- Claude Code stream-json

def claude_messages(run: Path, frames: Frames):
    events = [json.loads(line) for line in (run / "agent.jsonl").open()]
    init = next(e for e in events if e.get("type") == "system" and e.get("subtype") == "init")
    tool_names = sorted(_strip(t) for t in init["tools"] if t.startswith(PREFIX))
    out, cur, cur_id, names = [], None, None, {}
    for e in events:
        if e.get("type") == "assistant":
            msg = e["message"]
            if msg["id"] != cur_id:
                cur = {"role": "assistant", "content": ""}
                out.append(cur)
                cur_id = msg["id"]
            for b in msg["content"]:
                if b["type"] == "text" and b["text"].strip():
                    cur["content"] = (cur["content"] + "\n\n" if cur["content"] else "") + sanitize(b["text"])
                elif b["type"] == "thinking" and b.get("thinking", "").strip():
                    cur["reasoning_content"] = (cur.get("reasoning_content", "") + b["thinking"]).strip()
                elif b["type"] == "tool_use":
                    names[b["id"]] = _strip(b["name"])
                    cur.setdefault("tool_calls", []).append({
                        "id": b["id"], "type": "function",
                        "function": {"name": _strip(b["name"]), "arguments": json.dumps(b["input"], ensure_ascii=False)}})
        elif e.get("type") == "user":
            cur_id = None
            content = e["message"]["content"]
            if isinstance(content, str):
                out.append({"role": "user", "content": sanitize(content)})
                continue
            for b in content:
                if b.get("type") != "tool_result":
                    if b.get("type") == "text":
                        out.append({"role": "user", "content": sanitize(b["text"])})
                    continue
                blocks = b["content"] if isinstance(b["content"], list) else [{"type": "text", "text": b["content"]}]
                parts = []
                for i, x in enumerate(blocks):
                    if x["type"] == "image":
                        parts.append({"type": "image", "image": frames.save(x["source"]["data"], _label(blocks, i, "text"))})
                    elif x["type"] == "text":
                        parts.append({"type": "text", "text": sanitize(x["text"])})
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "name": names.get(b["tool_use_id"], ""),
                            "content": parts})
    return [m for m in out if m["role"] != "assistant" or m["content"] or m.get("tool_calls")], tool_names


# ---------------------------------------------------------------- Codex rollout

def codex_tools(run: Path):
    for line in (run / "codex-rollout.jsonl").open():
        p = json.loads(line).get("payload") or {}
        if p.get("type") == "additional_tools":
            for ns in p["tools"]:
                if ns.get("name") == "mcp__ruibench":
                    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                              "parameters": t.get("parameters", {})}} for t in ns["tools"]]
    raise ValueError(f"no ruibench tools in {run}")


def codex_messages(run: Path, frames: Frames):
    out, cur, names = [], None, {}
    for line in (run / "codex-rollout.jsonl").open():
        r = json.loads(line)
        if r.get("type") != "response_item":
            continue
        p = r["payload"]
        t = p.get("type")
        if t == "message" and p.get("role") == "assistant":
            text = "".join(c.get("text", "") for c in p["content"] if c.get("type") == "output_text").strip()
            if cur is None or cur.get("tool_calls"):
                cur = {"role": "assistant", "content": ""}
                out.append(cur)
            if text:
                cur["content"] = (cur["content"] + "\n\n" if cur["content"] else "") + sanitize(text)
        elif t == "function_call":
            if cur is None:
                cur = {"role": "assistant", "content": ""}
                out.append(cur)
            names[p["call_id"]] = p["name"]
            cur.setdefault("tool_calls", []).append({"id": p["call_id"], "type": "function",
                                                     "function": {"name": p["name"], "arguments": p["arguments"]}})
        elif t == "function_call_output":
            cur = None
            blocks = p["output"] if isinstance(p["output"], list) else [{"type": "input_text", "text": str(p["output"])}]
            parts = []
            for i, x in enumerate(blocks):
                if x["type"] == "input_image":
                    data = x["image_url"].split(",", 1)[1]
                    parts.append({"type": "image", "image": frames.save(data, _label(blocks, i, "text"))})
                elif x["type"] == "input_text":
                    parts.append({"type": "text", "text": sanitize(x["text"])})
            out.append({"role": "tool", "tool_call_id": p["call_id"], "name": names.get(p["call_id"], ""), "content": parts})
    return [m for m in out if m["role"] != "assistant" or m["content"] or m.get("tool_calls")]


# ---------------------------------------------------------------- one run

def convert_run(run: Path, task: str, agent: str, tier: str, lst: dict, tools: list, grasps, out: Path, quality: int,
                revision: str):
    res = json.loads((run / "result.json").read_text())
    column = {"program": "code"}.get(res["column"], res["column"])
    uid = f"ruibench_real_{res['task']}_{agent}_{column}"
    frames = Frames(out, uid, quality)
    if agent == "claude-code":
        msgs, names = claude_messages(run, frames)
        declared = sorted(t["function"]["name"] for t in tools)
        if names != declared:
            raise ValueError(f"{uid}: Claude's tools {names} differ from the schema's {declared}")
    else:
        msgs = codex_messages(run, frames)
    messages = [{"role": "user", "content": sanitize((run / "prompt.txt").read_text().strip())}] + msgs
    row_l = lst.get((task, agent, column), {})
    verdict = res.get("verdict") or {}
    success = bool(verdict.get("success"))
    if success:
        evidence = (f"Judged at the real robot by the operator against the task's criterion ({verdict.get('criterion')}): "
                    f"success" + (f", scored {row_l['score']}" if row_l.get("score", "—") != "—" else "") + ".")
    else:
        g, r = grasps
        evidence = (f"Judged at the real robot by the operator: fail ({row_l.get('comment') or verdict.get('note')}). "
                    f"Robot log: {g} grasp(s) holding an object, {r} release(s). Kept as goal-directed partial progress after review.")
    meta = {
        "episode_id": f"{task}/{AGENTS[agent]}/{run.name}",
        "benchmark": "custom_ruibench",
        "suite_or_task": f"{SUITES[res['task'][:2]]}/{res['task']}",
        "task_id": res["task"],
        "level": res["level"],
        "seed": res["seed"],
        "layout_id": LAYOUT_EXCEPTIONS.get((res["task"], agent, column), f"real_{res['task']}_easy_s15"),
        "split": "eval",
        "success": success,
        "outcome_tier": "success_complete" if success else "goal_directed_partial",
        "success_evidence": evidence,
        "agent": res["agent"],
        "harness": res["harness"],
        "model": res["model"],
        "agent_cli": res.get("agent_cli"),
        "effort": res.get("effort"),
        "interface": res["profile"],
        "interface_column": column,
        "ruikit_version": res.get("version"),
        "engine": "franka_real",
        "replies": res.get("replies"),
        "wall_seconds": res.get("wall_seconds"),
        "end_reason": res.get("reason"),
        "operator_score": row_l.get("score") if row_l.get("score", "—") != "—" else None,
        "operator_comment": row_l.get("comment") if row_l.get("comment", "—") != "—" else None,
        "video_clip": row_l.get("clip"),
        "source_run": f"https://huggingface.co/datasets/{SOURCE}/tree/{revision}/{run.relative_to(run.parents[3]).as_posix()}",
    }
    if (res["task"], agent, column) in LAYOUT_EXCEPTIONS:
        meta["layout_note"] = ("Rerun on 2026-11-22 after the 11-04 camera original was lost; the dark-green distractor "
                               "plank was left off the mat, so the agent saw one block fewer than in the other CL3 runs.")
    supervise = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    return {"uid": uid, "tools": tools, "messages": messages, "supervise": supervise, "meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="local copy of aaroncaozj/ruibench-real-video")
    ap.add_argument("--agent", required=True, choices=sorted(AGENTS))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--revision", default="ef7d537a1c146309bc94ddcd684cded378726516")
    ap.add_argument("--runs", nargs="*", help="only these run folders (task/runs/<agent>/<run>)")
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()
    lst = rolloutlist(args.src / "ROLLOUTLIST.md")
    # the server's tool list for every interface, from Codex's rollouts
    schemas = {}
    for p in sorted(args.src.glob(f"*/runs/{AGENTS['codex']}/*/codex-rollout.jsonl")):
        prof = json.loads((p.parent / "result.json").read_text())["profile"]
        schemas.setdefault(prof, codex_tools(p.parent))
    rows, kept, dropped = [], 0, 0
    for res_path in sorted(args.src.glob(f"*/runs/{AGENTS[args.agent]}/*/result.json")):
        run = res_path.parent
        rel = run.relative_to(args.src).as_posix()
        if args.runs and rel not in args.runs:
            continue
        res = json.loads(res_path.read_text())
        success = bool((res.get("verdict") or {}).get("success"))
        if not success and rel in EXCLUDED:
            dropped += 1
            continue
        tier = "success_complete" if success else "goal_directed_partial"
        rows.append(convert_run(run, rel.split("/")[0], args.agent, tier, lst, schemas[res["profile"]],
                                None if success else grasps_from_log(run), args.out, args.quality, args.revision))
        kept += 1
    with (args.out / "rollouts.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{args.agent}: kept {kept}, left out {dropped}", file=sys.stderr)


if __name__ == "__main__":
    main()
