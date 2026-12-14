"""Reproduce the released four-task INTACT+SADL Direct result, unchanged evaluator.

Three training seeds x four tasks x three evaluation seeds x 100 episodes.
Each evaluation is a separate official evaluate.py process. Resumable progress,
source/checkpoint provenance, protocol validation, and live reports are stored
outside official source and model directories.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('pusht', 'cube', 'reacher', 'tworoom')
TRAIN_SEEDS = (3072, 3073, 3074)
EVAL_SEEDS = (0, 1, 42)
REFERENCE = {
    'pusht': {'mean': 85.67, 'sd': 0.88, 'train_seed_successes': [255, 256, 260]},
    'cube': {'mean': 100.0, 'sd': 0.0, 'train_seed_successes': [300, 300, 300]},
    'reacher': {'mean': 93.44, 'sd': 1.71, 'train_seed_successes': [279, 286, 276]},
    'tworoom': {'mean': 100.0, 'sd': 0.0, 'train_seed_successes': [300, 300, 300]},
    'macro': {'mean': 94.78, 'sd': 0.35},
}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def key(train_seed, task, eval_seed):
    return f's{train_seed}_{task}_e{eval_seed}'


def validate_output(output, train_seed, task, eval_seed, checkpoint=None):
    aggregate = json.loads(output.read_text())
    rows = aggregate['seeds']
    if len(rows) != 1 or rows[0]['seed'] != eval_seed or rows[0]['episodes'] != 100:
        raise ValueError(f'Unexpected episode count/seeds: {output}')
    checkpoint = (Path(checkpoint) if checkpoint is not None else
                  ROOT / f'hf/checkpoints/intact/four_task/seed{train_seed}/{task}')
    if aggregate['checkpoint'] != str(checkpoint) or aggregate['planner'] != 'direct' or aggregate['task'] != task:
        raise ValueError(f'Unexpected checkpoint/task/planner: {output}')
    sidepath = output.parent / f'{output.stem}_seed{eval_seed}/evaluation.txt.json'
    side = json.loads(sidepath.read_text())
    expected = dict(num_eval=100, seed=eval_seed, solver_batch_size=1, horizon=5,
                    receding_horizon=5, action_block=5, goal_offset_steps=25, eval_budget=50)
    for field, expected_value in expected.items():
        if side.get(field) != expected_value:
            raise ValueError(f'{field}: {side.get(field)} != {expected_value}')
    if len(side['episodes']) != 100 or sum(bool(row['success']) for row in side['episodes']) != rows[0]['successes']:
        raise ValueError('Episode records differ from reported successes')
    trace = side['solver_trace']
    if trace['get_cost_calls'] or trace['candidate_sequences']:
        raise ValueError('Direct planner scored candidates')
    history = side['action_history_protocol']
    if history['current_dataset_row_action_used'] or history['target_action_visible'] or history['slots'] != 5:
        raise ValueError('Causal history protocol changed')
    process = side['process']
    if process['torch'] != '2.6.0+cu124':
        raise ValueError('Unexpected PyTorch version')
    if side['numerics_start']['float32_matmul_precision'] != 'highest':
        raise ValueError('FP32 matmul precision differs from default')
    if side['numerics_start'] != side['numerics_end']:
        raise ValueError('Numerics flags changed during evaluation')
    return dict(train_seed=train_seed, task=task, eval_seed=eval_seed,
                episodes=100, successes=rows[0]['successes'], success_rate=rows[0]['success_rate'],
                evaluation_seconds=side['eval_total_time'], output=str(output), sidecar=str(sidepath),
                zero_search_verified=True, causal_history_verified=True,
                episode_manifest_sha256=hashlib.sha256(json.dumps(
                    [side['eval_episodes'], side['eval_start_steps']], sort_keys=True).encode()).hexdigest())


def summarize(out, state):
    completed = state['completed']
    table, complete_rates = [], {}
    for task in TASKS:
        per_seed = []
        for seed in TRAIN_SEEDS:
            rows = [row for row in completed if row['task'] == task and row['train_seed'] == seed]
            if len(rows) == len(EVAL_SEEDS):
                rate = 100 * sum(row['successes'] for row in rows) / 300
                per_seed.append(dict(train_seed=seed, successes=sum(row['successes'] for row in rows),
                                     episodes=300, success_rate=rate))
                complete_rates[task, seed] = rate
        row = dict(task=task, completed_episodes=sum(x['episodes'] for x in completed if x['task'] == task),
                   planned_episodes=900, per_training_seed=per_seed, reference=REFERENCE[task])
        if len(per_seed) == len(TRAIN_SEEDS):
            rates = [x['success_rate'] for x in per_seed]
            row.update(mean=statistics.mean(rates), sd=statistics.stdev(rates),
                       difference_pp=statistics.mean(rates) - REFERENCE[task]['mean'])
        table.append(row)
    macro = None
    if len(complete_rates) == 12:
        rates = [statistics.mean(complete_rates[task, seed] for task in TASKS) for seed in TRAIN_SEEDS]
        macro = dict(per_training_seed=rates, mean=statistics.mean(rates), sd=statistics.stdev(rates),
                     reference=REFERENCE['macro'], difference_pp=statistics.mean(rates)-REFERENCE['macro']['mean'])
    result = dict(status=state['status'], updated_at=now(), model='INTACT+SADL four_task', planner='direct',
                  completed_cells=len(completed), planned_cells=36, completed_episodes=100*len(completed),
                  planned_episodes=3600, tasks=table, macro=macro, source_commit=state['source_commit'],
                  protocol='Official SADL evaluate.py; eval seeds 0/1/42 x 100; training seeds 3072/3073/3074',
                  not_retraining=True, wall_time_not_a_latency_benchmark=True)
    atomic_json(out/'summary.json', result)
    lines = ['# INTACT+SADL 四任务模型 Direct 推理复现', '',
             f"状态：{state['status']}；已完成 {len(completed)}/36 个评测单元（{100*len(completed)}/3600 episodes）。", '',
             '官方发布权重；三个训练种子 × 三个评测种子 × 每次 100 episodes。',
             '均值与样本标准差跨训练种子计算；未完成三组训练种子的任务不填最终成绩。', '',
             '| 任务 | 进度 | 本机成功率 mean ± SD (%) | 论文 mean ± SD (%) | 差值 (百分点) |',
             '|---|---:|---:|---:|---:|']
    for row in table:
        observed = f"{row['mean']:.2f} ± {row['sd']:.2f}" if 'mean' in row else '待完成'
        delta = f"{row['difference_pp']:+.2f}" if 'mean' in row else '—'
        ref = row['reference']
        lines.append(f"| {row['task']} | {row['completed_episodes']}/900 | {observed} | {ref['mean']:.2f} ± {ref['sd']:.2f} | {delta} |")
    if macro:
        lines.append(f"| Macro | 3600/3600 | {macro['mean']:.2f} ± {macro['sd']:.2f} | 94.78 ± 0.35 | {macro['difference_pp']:+.2f} |")
    lines += ['', '## 各训练种子', '', '| Task | Train seed | Successes / episodes | SR (%) |', '|---|---:|---:|---:|']
    for row in table:
        for seed in row['per_training_seed']:
            lines.append(f"| {row['task']} | {seed['train_seed']} | {seed['successes']}/300 | {seed['success_rate']:.4f} |")
    lines += ['', '## 运行信息', '', f"- Source commit: `{state['source_commit']}`",
              '- Python 3.10 / PyTorch 2.6.0+cu124 / FP32 / solver batch 1 / RTX 4090。',
              '- Goal offset 25；动作预算 50；规划长度 5；每 5 步重规划；5 个真实历史动作。',
              '- 使用原样官方 evaluate.py；每个评测单元保存命令、原始日志、配置、逐 episode 记录和数值后端快照。',
              '- 同机另有 LeWM 训练进程；耗时不作为推理延迟基准。',
              '- 本次范围为四任务联合模型 Direct；单任务模型及 Guarded A 不计入该主结果。',
              '- `status.json` 为实时进度，`contract.json` 为运行约定，`summary.json` 为机器可读汇总。', '']
    temporary=out/'RESULTS.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(out/'RESULTS.md')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock=(out/'runner.lock').open('a+')
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    subprocess.run(['git','diff','--exit-code','HEAD','--'],cwd=ROOT,check=True,stdout=subprocess.PIPE)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sources={str(p.relative_to(ROOT)):sha256(p) for p in sorted(
        [ROOT/'evaluate.py',ROOT/'env.sh',*list((ROOT/'eval').glob('*.py')),
         *list((ROOT/'src/model').rglob('*.py')),*list((ROOT/'src/model/config/eval').rglob('*.yaml'))])}
    assets=json.loads((ROOT/'deployment/assets.json').read_text())
    asset_hashes={r['path']:r['sha256'] for r in assets['downloaded_assets']}
    checkpoints={}
    for seed in TRAIN_SEEDS:
        for task in TASKS:
            path=ROOT/f'hf/checkpoints/intact/four_task/seed{seed}/{task}/weights_epoch_1.pt'
            value=sha256(path)
            if value != asset_hashes[str(path.relative_to(ROOT/'hf'))]:
                raise ValueError(f'Checkpoint hash mismatch: {path}')
            checkpoints[str(path.relative_to(ROOT))]=value
    contract=dict(source_commit=commit,source_hashes=sources,checkpoint_hashes=checkpoints,
                  tasks=list(TASKS),train_seeds=list(TRAIN_SEEDS),eval_seeds=list(EVAL_SEEDS),
                  episodes_per_cell=100,planner='direct',setting='four_task',gpu='0',
                  official_source_unmodified=True,reference_source='RESULTS.md',reference=REFERENCE,
                  runtime_environment={k:os.environ.get(k) for k in (
                      'TORCHDYNAMO_DISABLE','MUJOCO_GL','PYOPENGL_PLATFORM','OMP_NUM_THREADS')})
    contract_file=out/'contract.json'
    if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
        raise ValueError('Refusing resume with changed contract')
    atomic_json(contract_file,contract)
    state=dict(status='running',pid=os.getpid(),started_at=now(),source_commit=commit,
               planned_cells=36,planned_episodes=3600,completed=[],current=None,errors=[])
    if (out/'status.json').exists():
        state['started_at']=json.loads((out/'status.json').read_text())['started_at']
    def save():
        state['updated_at']=now()
        atomic_json(out/'status.json',state)
        summarize(out,state)
    save()
    child=None
    def stop(signum, frame):
        nonlocal child
        state['status']='interrupted'
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
        save()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    started=time.monotonic()
    for train_seed in TRAIN_SEEDS:
        for task in TASKS:
            for eval_seed in EVAL_SEEDS:
                name=key(train_seed,task,eval_seed)
                work=out/'cells'/name
                work.mkdir(parents=True,exist_ok=True)
                output=work/'result.json'
                if output.exists():
                    state['completed'].append(validate_output(output,train_seed,task,eval_seed))
                    save()
                    continue
                command=[sys.executable,str(ROOT/'evaluate.py'),'--checkpoint',
                         str(ROOT/f'hf/checkpoints/intact/four_task/seed{train_seed}/{task}'),
                         '--task',task,'--data-dir',str(ROOT/'hf/datasets'),'--planner','direct',
                         '--seeds',str(eval_seed),'--episodes','100','--gpu','0','--output',str(output)]
                atomic_json(work/'command.json',dict(command=command,cwd=str(ROOT),started_at=now()))
                state['current']=dict(cell=name,train_seed=train_seed,task=task,eval_seed=eval_seed,
                                      started_at=now(),log=str(work/'evaluate.log'))
                save()
                print(json.dumps(dict(event='start',**state['current'])),flush=True)
                begin=time.monotonic()
                with (work/'evaluate.log').open('w') as log:
                    child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                           env=os.environ.copy(),start_new_session=True)
                    while child.poll() is None:
                        state['current'].update(child_pid=child.pid,elapsed_seconds=round(time.monotonic()-begin,1))
                        save()
                        time.sleep(10)
                code=child.returncode
                child=None
                if code:
                    state['status']='failed'
                    state['errors'].append(dict(cell=name,exit_code=code,log=str(work/'evaluate.log')))
                    save()
                    raise SystemExit(f'Official evaluator failed: {name}; inspect {work}')
                try:
                    row=validate_output(output,train_seed,task,eval_seed)
                except Exception as exc:
                    state['status']='failed'
                    state['errors'].append(dict(cell=name,error=repr(exc)))
                    save()
                    raise
                row['wall_seconds']=round(time.monotonic()-begin,2)
                state['completed'].append(row)
                state['current']=None
                save()
                print(json.dumps(dict(event='complete',**row)),flush=True)
    state['status']='complete'
    state['finished_at']=now()
    state['this_invocation_wall_seconds']=round(time.monotonic()-started,2)
    save()
    atomic_json(out/'COMPLETE.json',dict(completed_at=now(),cells=36,episodes=3600,summary=str(out/'summary.json')))
    print(json.dumps(dict(event='complete_all',output=str(out),episodes=3600)),flush=True)


if __name__=='__main__':
    main()
