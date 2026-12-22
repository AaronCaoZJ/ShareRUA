"""Export RoboTwin GPT keyframes to ShareRUA. Requires PyAV and Pillow.

python converter.py /path/to/robotwin_GPT --out staging [--limit 5]
Use the accompanying contract.json and submission.json with the ShareRUA kit.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

import av

CAMERAS = ['left_camera', 'right_camera', 'head_camera']


def vector(values, target=False):
    keys = (['left_joint_target_rad', 'left_gripper_target', 'right_joint_target_rad', 'right_gripper_target']
            if target else ['left_joint_rad', 'left_gripper_command', 'right_joint_rad', 'right_gripper_command'])
    if len(values) != 14:
        raise ValueError('Expected 14 ALOHA values')
    def fmt(x):
        num = Decimal(str(x)).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP)
        if not num.is_finite() or float(num) != x:
            raise ValueError('Expected finite four-place source values')
        return format(num if num else abs(num), '.4f')
    parts = [values[:6], values[6:7], values[7:13], values[13:]]
    return '{' + ', '.join(f'"{k}": [' + ', '.join(map(fmt, v)) + ']' for k, v in zip(keys, parts)) + '}'


def extract(root, folder, ep, selected, name):
    meta = ep['videos'][name]
    path = root / meta['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError(f'Video checksum mismatch for {path}')
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        count = 0
        for i, frame in enumerate(video.decode(stream)):
            count += 1
            if (frame.width, frame.height) != (320, 240) or frame.pts * frame.time_base != Fraction(i, 10):
                raise ValueError(f'Unexpected video grid {name} at {i}')
            if i not in selected:
                continue
            ref = selected[i]['observation']['image'][name]
            if (ref['video_path'] != meta['path'] or ref['frame_index'] != i or
                    ref['pts'] * Fraction(ref['time_base']) != frame.pts * frame.time_base):
                raise ValueError(f'Bad camera reference {name} at {i}')
            frame.to_image().save(folder / f'{i:05d}_{name}.png', compress_level=2)
        if count != ep['num_steps'] + 1 or count != meta['frame_count']:
            raise ValueError(f'Missing frames in {path}')


def convert(root, out, row):
    raw = (root / row['rollout']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(row['rollout'])
    ep = json.loads(raw)
    for key in ('episode_index','source_episode_id','task','instruction','seed','num_steps','success',
                'num_keyframes','termination_reason','outcome','slot'):
        if row[key] != ep[key]:
            raise ValueError(f'Index mismatch at {key}')
    uid = f"robotwin_gpt_{ep['episode_index']:06d}"
    folder = out / 'frames' / uid
    folder.mkdir(parents=True, exist_ok=True)
    selected = {}
    for i, step in enumerate(ep['steps']):
        if step['step_index'] != i or step['environment_step'] != i+1 or step['observation']['step'] != i:
            raise ValueError(f'Invalid step alignment in {uid}')
        if step['cot'] is not None:
            if not (step['decision_start'] and step['chunk_index']==0 and step['annotation_status']=='completed'
                    and step['keyframe']['step_index']==i and step['cot'].strip()):
                raise ValueError(f'Bad keyframe {uid} {i}')
            selected[i] = step
        elif step['annotation_status'] != 'not_required':
            raise ValueError(f'Incomplete keyframe {uid} {i}')
    if not selected or len(selected) != row['num_keyframes'] or len(ep['steps']) != row['num_steps']:
        raise ValueError(f'Incomplete rollout {uid}')
    for name in CAMERAS:
        extract(root,folder,ep,selected,name)
    messages = [dict(role='system',content=(
        f"Task: {ep['instruction']}\nAt each sampled decision start, explain the move in <think>...</think> "
        "and output the first executed ALOHA command as JSON. Use left_joint_target_rad, left_gripper_target, "
        "right_joint_target_rad and right_gripper_target. Joint targets are absolute radians. "
        "Gripper commands range from 0 closed to 1 open. State grippers are previous commands."))]
    supervise = []
    for i, step in selected.items():
        blocks = [dict(type='image', image=f'frames/{uid}/{i:05d}_{c}.png') for c in CAMERAS]
        blocks.append(dict(type='text',text=(f"Step {i} ({step['timestamp']} simulated seconds)\n"
                    f"Camera order: {', '.join(CAMERAS)}\nState: {vector(step['observation']['state'])}")))
        messages.append(dict(role='user',content=blocks))
        supervise.append(len(messages))
        messages.append(dict(role='assistant',content=f"<think>{step['cot']}</think>\n{vector(step['action'], True)}"))
    meta = {k:row[k] for k in ('episode_index','source_episode_id','task','slot','seed','candidate',
        'protocol_version','num_steps','action_decisions','success','outcome','termination_reason')}
    meta.update(benchmark='robotwin', suite_or_task=ep['task'], episode_id=uid, split='eval',
                layout_id=f"{ep['task']}_seed{ep['seed']}", success_evidence='Native evaluation result',
                source_step_indices=list(selected), policy_calls=[s['policy_call'] for s in selected.values()],
                annotation_revision=[s['cot_provenance']['revision'] for s in selected.values()])
    return dict(uid=uid, messages=messages, supervise=supervise, meta=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    manifest=json.loads((args.source/'manifest.json').read_text())
    rows=list(map(json.loads,(args.source/manifest['index']).read_text().splitlines()))
    if [e['episode_index'] for e in rows] != manifest['episode_indices'] or manifest['camera_order'] != CAMERAS:
        raise ValueError('Unexpected order')
    args.out.mkdir(parents=True,exist_ok=True)
    tmp=args.out/'rollouts.jsonl.tmp'
    with ThreadPoolExecutor(args.workers) as pool, tmp.open('w',encoding='utf-8') as stream:
        for obj in pool.map(lambda e: convert(args.source,args.out,e),rows[:args.limit]):
            stream.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(args.out/'rollouts.jsonl')
    print(f'Converted {len(rows[:args.limit])} episodes')


if __name__=='__main__':
    main()
