#!/usr/bin/env python3
"""showlab/RUIBench-Rollouts -> ShareRUA rollouts.jsonl + frames/.

The source keeps one LlamaFactory row per model request: the whole conversation so far, rendered by
Qwen3.5's chat template, with only the latest six pictures attached (older ones replaced by a note),
and the reply to train as the last message.  A reply sent off on purpose (a perturbed reply of the
scripted reference) has no row of its own; it only shows in the history of the rows after it.

This converter folds the rows of one episode into one ShareRUA row:
  * the conversation is the episode's last row, parsed back into structured messages -- tools into the
    top-level `tools`, each reply's <tool_call> blocks into `tool_calls`, each <tool_response> into a
    `tool` message, and the pictures that follow into a `user` message with image blocks;
  * every picture is restored to its place from the row in which it was still attached;
  * `supervise` lists the replies that were the last message of some row (trained); the others
    (perturbed) stay in `messages` as causal context only.
Every parsed message is rendered back with the same template and must equal the source text exactly,
except that an integer -0 the model wrote reads back as 0 (the harness re-serialised it so in later
history).  An episode with a trained reply that does nothing -- empty, or a call to a tool with no
name -- is left out.

    python3 converter.py --src <RUIBench-Rollouts download> --out <staging dir> [--folders delta ...] [--limit N]
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

FOLDERS = {  # folder -> interface id, as in the source README
    "joint": "rui.joint/v1+aids", "delta": "rui.delta/v1+aids", "step": "rui.step/v1+aids",
    "pose": "rui.pose/v1+aids", "point": "rui.point/v1+aids", "skill": "rui.skill/v1+aids",
    "program-joint": "rui.code-joint/v1+aids", "program-delta": "rui.code-delta/v1+aids",
    "program-step": "rui.code-step/v1+aids", "program-pose": "rui.code/v1+aids",
    "program-point": "rui.code-point/v1+aids", "program-skill": "rui.code-skill/v1+aids",
}
SUITES = {"WK": "world_knowledge", "CL": "in_context_learning", "DS": "discovery", "DI": "dynamic_interaction",
          "CR": "contact_rich"}
THINK = "<think>\n\n</think>\n\n"
TURN_BREAK = "<|im_end|>\n<|im_start|>user\n"
DROPPED = ": dropped from the history to save space]"
SLOT = re.compile(r"\[([^\[\]]+)\] (\S+) (\d+)x(\d+)(<image>|\[\[\1\] \2 \3x\4" + re.escape(DROPPED) + ")")
CALL = re.compile(r"<tool_call>\n<function=([^>\n]+)>\n(.*?)</function>\n</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>\n", re.S)
NEG_ZERO = re.compile(r"(?<![\w.])-0(?![\w.])")  # JSON -0 parses to 0 and renders as 0


class Mismatch(Exception):
    pass


# ---------------------------------------------------------------- system prompt and tools

def split_system(text: str):
    a, b = text.index("<tools>\n") + len("<tools>\n"), text.index("\n</tools>")
    tools = [json.loads(line) for line in text[a:b].split("\n")]
    head, tail = text[:a], text[b:]
    cut = tail.index("</IMPORTANT>") + len("</IMPORTANT>")
    footer, system = tail[:cut], tail[cut:]
    if not system.startswith("\n\n"):
        raise Mismatch("system prompt layout")
    return head, footer, tools, system[2:]


def render_system(head, footer, tools, system):
    return head + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools) + footer + "\n\n" + system


# ---------------------------------------------------------------- replies

def _param_types(tools):
    out = {}
    for t in tools:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties") or {}
        out[f["name"]] = {k: v.get("type") for k, v in props.items()}
    return out


def _value(raw: str, typ):
    if typ == "string":
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _render_value(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def parse_reply(text: str, types: dict, turn: int):
    body = text[len(THINK):] if text.startswith(THINK) else text
    if "<function=>" in body:
        raise Mismatch("reply calls a tool with no name")
    first = body.find("<tool_call>")
    words = body if first < 0 else body[:first]
    calls, pos = [], first
    if first >= 0:
        for k, m in enumerate(CALL.finditer(body, first)):
            if m.start() != pos:
                raise Mismatch(f"text between tool calls: {body[pos:m.start()]!r}")
            name, inner = m.group(1), m.group(2)
            args, ipos = {}, 0
            for pm in PARAM.finditer(inner):
                if pm.start() != ipos:
                    raise Mismatch("parameter layout")
                args[pm.group(1)] = _value(pm.group(2), types.get(name, {}).get(pm.group(1)))
                ipos = pm.end()
            if ipos != len(inner):
                raise Mismatch("parameter tail")
            calls.append({"id": f"call_{turn:03d}_{k}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
            pos = m.end() + (1 if body[m.end():m.end() + 1] == "\n" and m.end() + 1 < len(body) else 0)
        if pos != len(body):
            raise Mismatch(f"reply tail: {body[pos:]!r}")
    if not calls and not words.strip():
        raise Mismatch("empty reply")
    msg = {"role": "assistant", "content": words.rstrip("\n") if calls else words}
    if calls:
        msg["tool_calls"] = calls
    if NEG_ZERO.sub("0", render_reply(msg)) != NEG_ZERO.sub("0", body):
        raise Mismatch("reply round trip")
    return msg


def render_reply(msg):
    out = msg.get("content") or ""
    calls = msg.get("tool_calls") or []
    if calls and out:
        out += "\n\n"
    rendered = []
    for c in calls:
        args = json.loads(c["function"]["arguments"])
        params = "".join(f"<parameter={k}>\n{_render_value(v)}\n</parameter>\n" for k, v in args.items())
        rendered.append(f"<tool_call>\n<function={c['function']['name']}>\n{params}</function>\n</tool_call>")
    return out + "\n".join(rendered)


# ---------------------------------------------------------------- observations

def parse_observation(text: str, calls: list):
    """A rendered user turn: <tool_response> blocks for the reply's calls, then optionally the pictures
    those calls returned (a second user message the template merged in)."""
    if not text.startswith("<tool_response>\n"):
        return [{"role": "user", "content": text}], None
    responses, pictures = text, None
    if TURN_BREAK in text:
        responses, pictures = text.split(TURN_BREAK, 1)
    blocks = responses.split("\n</tool_response>\n<tool_response>\n")
    if not (blocks[0].startswith("<tool_response>\n") and blocks[-1].endswith("\n</tool_response>")):
        raise Mismatch("tool response layout")
    blocks[0] = blocks[0][len("<tool_response>\n"):]
    blocks[-1] = blocks[-1][: -len("\n</tool_response>")]
    if len(blocks) != len(calls):
        raise Mismatch(f"{len(blocks)} responses for {len(calls)} calls")
    out = [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": b}
           for c, b in zip(calls, blocks)]
    return out, pictures


def picture_message(text: str, images: list):
    """The pictures turn as text + image blocks; `images` holds this turn's restored paths in order."""
    content, pos = [], 0
    for k, m in enumerate(SLOT.finditer(text)):
        if images[k] is None:                       # not in the source: keep its note as text
            content.append({"type": "text", "text": text[pos:m.end()]})
        else:
            lead = text[pos:m.start()] + f"[{m.group(1)}] {m.group(2)} {m.group(3)}x{m.group(4)}"
            content.append({"type": "text", "text": lead})
            content.append({"type": "image", "image": images[k]})
        pos = m.end()
    if text[pos:]:
        content.append({"type": "text", "text": text[pos:]})
    return {"role": "user", "content": content}


# ---------------------------------------------------------------- episodes

def _norm(m):
    c = m["content"]
    if m["role"] != "assistant":
        return c
    return NEG_ZERO.sub("0", c[len(THINK):] if c.startswith(THINK) else c)


def episodes(rows):
    """Group consecutive rows of one episode: same system prompt, longer, same replies."""
    cur = []
    for r in rows:
        msgs = r["messages"]
        if cur:
            last = cur[-1]["messages"]
            same = (len(msgs) > len(last) and msgs[0]["content"] == last[0]["content"]
                    and all(_norm(a) == _norm(b) for a, b in zip(last, msgs) if a["role"] == "assistant"))
            if not same:
                yield cur
                cur = []
        cur.append(r)
    if cur:
        yield cur


def slots(messages):
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "user":
            for s in SLOT.finditer(m["content"]):
                out.append((i, s.group(5) == "<image>"))
    return out


def restore_images(group):
    """Path of every picture slot of the episode, taken from rows where the picture is attached."""
    final = slots(group[-1]["messages"])
    paths = [None] * len(final)
    for r in group:
        kept = [k for k, (_, attached) in enumerate(slots(r["messages"])) if attached]
        if len(kept) != len(r["images"]):
            raise Mismatch(f"{len(kept)} <image> slots, {len(r['images'])} images")
        for k, p in zip(kept, r["images"]):
            if paths[k] not in (None, p):
                raise Mismatch(f"slot {k}: {paths[k]} vs {p}")
            paths[k] = p
    # a picture can be pushed out of the six-picture window before any trained request carried it
    # (a run of perturbed replies has no rows): the source never exported it, and no model saw it,
    # so it stays the note the source has in its place
    return paths


def convert_episode(group, folder):
    last = group[-1]["messages"]
    head, footer, tools, system = split_system(last[0]["content"])
    if render_system(head, footer, tools, system) != last[0]["content"]:
        raise Mismatch("system round trip")
    types = _param_types(tools)
    paths = restore_images(group)
    trained = {len(r["messages"]) - 1 for r in group}
    task = re.search(r"RUIBench task (\w+) \((\w+)\)", system)
    ep_dir = next(p.split("/")[-2] for p in paths if p is not None)
    out, supervise, perturbed, pic, calls, turn = [{"role": "system", "content": system}], [], [], 0, [], 0
    for i, m in enumerate(last[1:], 1):
        if m["role"] == "assistant":
            msg = parse_reply(m["content"], types, turn)
            turn += 1
            calls = msg.get("tool_calls") or []
            (supervise if i in trained else perturbed).append(len(out))
            out.append(msg)
        else:
            msgs, pictures = parse_observation(m["content"], calls)
            out += msgs
            if pictures is not None:
                n = len(SLOT.findall(pictures))
                out.append(picture_message(pictures, paths[pic:pic + n]))
                pic += n
            calls = []
    if pic != len(paths):
        raise Mismatch("picture count")
    if last[-1]["role"] != "assistant" or (len(last) - 1) not in trained:
        raise Mismatch("episode does not end on a trained reply")
    return {
        "uid": f"ruibench_sim_{folder}_{ep_dir}",
        "tools": tools,
        "messages": out,
        "supervise": supervise,
        "meta": {
            "episode_id": f"{folder}/{ep_dir}",
            "benchmark": "custom_ruibench",
            "suite_or_task": f"{SUITES.get(task.group(1)[:2], 'other')}/{task.group(1)}",
            "task_id": task.group(1),
            "level": task.group(2),
            "interface": FOLDERS[folder],
            "interface_folder": folder,
            "engine": "isaac",
            "split": "train",
            "success": True,
            "success_evidence": "RUIBench simulator scorer: the episode completed its task (source dataset keeps successful episodes only)",
            "source_rows": len(group),
            "pictures_not_in_source": sum(1 for p in paths if p is None),
            "turn_annotations": [{"msg_idx": k, "kind": "perturbed_reply_not_supervised"} for k in perturbed],
        },
    }, paths


def to_jpeg(src: Path, dst: Path, quality: int):
    from PIL import Image
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").save(dst, "JPEG", quality=quality, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="local copy of showlab/RUIBench-Rollouts")
    ap.add_argument("--out", required=True, type=Path, help="staging directory")
    ap.add_argument("--folders", nargs="*", default=list(FOLDERS))
    ap.add_argument("--jsonl", default="train.jsonl", help="file name inside each folder")
    ap.add_argument("--limit", type=int, default=0, help="episodes per folder (0: all)")
    ap.add_argument("--skip", type=int, default=0, help="skip this many episodes per folder first")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    out_rows = (args.out / "rollouts.jsonl").open("a" if args.append else "w")
    total = 0
    for folder in args.folders:
        n = skipped = skipped_bad = 0
        rows = (json.loads(line) for line in (args.src / folder / args.jsonl).open())
        for group in episodes(rows):
            if not group[-1]["messages"] or group[-1]["messages"][-1]["role"] != "assistant":
                continue
            if skipped < args.skip:
                skipped += 1
                continue
            try:
                row, paths = convert_episode(group, folder)
                mapping = {}
                for p in paths:
                    if p is not None and p not in mapping:
                        rel = "frames/" + p.replace("/images/", "/", 1).rsplit(".", 1)[0] + ".jpg"
                        to_jpeg(args.src / p, args.out / rel, args.quality)
                        mapping[p] = rel
            except (Mismatch, OSError, ValueError, KeyError, AttributeError) as e:
                ep = next((r["images"][0].split("/")[-2] for r in group if r["images"]), "?")
                print(f"SKIP {folder}/{ep}: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
                skipped_bad += 1
                continue
            for m in row["messages"]:
                if isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if b.get("type") == "image" and b["image"] in mapping:
                            b["image"] = mapping[b["image"]]
            out_rows.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if args.limit and n >= args.limit:
                break
        print(f"{folder}: {n} episodes, {skipped_bad} skipped", file=sys.stderr)
        total += n
    print(f"total {total} episodes", file=sys.stderr)


if __name__ == "__main__":
    main()
