"""Sequential from-scratch training and final-export Direct evaluation, resumable."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

from training_common import ROOT, TASKS, TRAIN_SEEDS, EVAL_SEEDS, cells
from reproduce_four_task_direct import REFERENCE, atomic_json, key, now, sha256, validate_output
from audit_reproduction import WORLD_HASH


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def check_inputs(contract):
    for name, expected in contract['source_hashes'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'Source changed: {name}')
    for row in contract['datasets']:
        path = Path(row['path'])
        stat = path.stat()
        if str(path.resolve()) != row['resolved'] or stat.st_size != row['bytes'] or stat.st_mtime_ns != row['mtime_ns']:
            raise ValueError(f'Dataset changed: {path}')


def summarize(out, state):
    table, rates = [], {}
    for task in TASKS:
        seeds = []
        for seed in TRAIN_SEEDS:
            rows = [r for r in state['evaluated'] if r['task'] == task and r['train_seed'] == seed]
            if len(rows) == 3:
                value = 100 * sum(r['successes'] for r in rows) / 300
                rates[task, seed] = value
                seeds.append(dict(train_seed=seed, successes=sum(r['successes'] for r in rows),
                                  episodes=300, success_rate=value))
        row = dict(task=task, per_training_seed=seeds, reference=REFERENCE[task],
                   completed_episodes=sum(r['episodes'] for r in state['evaluated'] if r['task'] == task))
        if len(seeds) == 3:
            row.update(mean=statistics.mean(r['success_rate'] for r in seeds),
                       sd=statistics.stdev(r['success_rate'] for r in seeds))
        table.append(row)
    macro = None
    if len(rates) == 12:
        values = [statistics.mean(rates[task, seed] for task in TASKS) for seed in TRAIN_SEEDS]
        macro = dict(mean=statistics.mean(values), sd=statistics.stdev(values), per_training_seed=values)
    result = dict(status=state['status'], updated_at=now(), from_scratch=True,
                  adaptation='1 GPU x 256 windows; official: 4 GPUs x 64 windows; accumulation=1',
                  training=state['training'], current=state.get('current'),
                  completed_eval_cells=len(state['evaluated']), planned_eval_cells=36,
                  completed_episodes=len(state['evaluated']) * 100, planned_episodes=3600,
                  tasks=table, macro=macro, errors=state['errors'])
    atomic_json(out / 'summary.json', result)
    lines = ['# INTACT+SADL 从头训练与训练后推理验证', '',
             f"状态：{state['status']}；训练完成 {sum(x.get('status') == 'complete' for x in state['training'].values())}/3 个种子；推理 {len(state['evaluated'])}/36 组。", '',
             '单卡适配：world_size=1、micro_batch=256；全局 batch=256，accumulation=1。',
             '其余使用官方四任务联合模型训练配置。随机初始化，3 个种子各训练完整 1 epoch（22,782 更新）。',
             '共享 BatchNorm、SIGReg 和 SADL 使用完整 256 窗口统计总体；不保证与四卡逐位一致。',
             '只评测最终训练导出模型，不按测试成绩挑选检查点。', '',
             '| Task | 已评测 episodes | 本次 mean ± SD (%) | 官方 mean ± SD (%) |',
             '|---|---:|---:|---:|']
    for row in table:
        value = f"{row['mean']:.2f} ± {row['sd']:.2f}" if 'mean' in row else '待完成'
        ref = row['reference']
        lines.append(f"| {row['task']} | {row['completed_episodes']}/900 | {value} | {ref['mean']:.2f} ± {ref['sd']:.2f} |")
    if macro:
        lines.append(f"| Macro | 3600/3600 | {macro['mean']:.2f} ± {macro['sd']:.2f} | 94.78 ± 0.35 |")
    lines += ['', '## 训练进度', '', '| Training seed | 阶段 | 更新数 |', '|---|---|---:|']
    for seed in TRAIN_SEEDS:
        item = state['training'].get(str(seed), {})
        progress = item.get('progress') or {}
        lines.append(f"| {seed} | {item.get('status', 'queued')} | {progress.get('step', 0)}/22782 |")
    lines += ['', '推理：每个训练种子 × 四任务 × 评测种子 0/1/42 × 100 episodes，Direct，FP32，solver batch=1。',
              '所有子进程顺序执行。数据集核验路径、大小和修改时间；源码、权重和评测记录保留哈希。',
              'status.json 为进度，provenance.json 为输入约定，各训练目录 AUDIT.json 为训练完成审计。', '']
    temporary = out / 'RESULTS.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(out / 'RESULTS.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'runner.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    probe_path = args.probe.resolve()
    probe = read(probe_path / 'verification.json')
    if not probe or probe['status'] != 'PASS' or probe['global_batch'] != 256 or probe['optimizer_steps'] < 3:
        raise ValueError('A successful full-batch training probe is required')
    if read(probe_path / 'contract.json')['contract'] != cells()['INTACT_4T_S3072']:
        raise ValueError('Probe used different training settings')
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD', '--'], cwd=ROOT, check=True)
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    sources = [p for p in tracked if p and (p.endswith(('.py', '.yaml', '.json')))]
    sources += ['env.sh', 'datasets.json', 'deployment/training_common.py',
                'deployment/probe_training_batch.py', 'deployment/reproduce_training.py',
                'deployment/audit_trained_cell.py', 'deployment/reproduce_four_task_direct.py',
                'deployment/audit_reproduction.py']
    datasets = []
    paths = read(ROOT / 'datasets.json')
    for task in TASKS:
        path = Path(paths[task]['train'])
        stat = path.stat()
        datasets.append(dict(task=task, path=str(path), resolved=str(path.resolve()),
                             bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    contract = dict(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    source_hashes={p: sha256(ROOT / p) for p in sorted(sources)},
                    datasets=datasets, cells=cells(), from_scratch=True, initialization_checkpoint=None,
                    train_seeds=list(TRAIN_SEEDS), tasks=list(TASKS), eval_seeds=list(EVAL_SEEDS),
                    episodes_per_cell=100, planner='direct',
                    changed_from_official=['world_size: 4 -> 1', 'micro_batch: 64 -> 256'],
                    probe=str(probe_path), probe_sha256=sha256(probe_path / 'verification.json'),
                    environment={k: os.environ.get(k) for k in ('TORCHDYNAMO_DISABLE', 'MUJOCO_GL',
                                'PYOPENGL_PLATFORM', 'OMP_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')})
    existing = read(out / 'provenance.json')
    if existing is not None and existing != contract:
        raise ValueError('Refusing resume with changed source, configuration or data')
    atomic_json(out / 'provenance.json', contract)
    atomic_json(out / 'matrix.single_gpu.json', cells())
    if not (out / 'requirements.freeze.txt').exists():
        freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
        (out / 'requirements.freeze.txt').write_text(freeze)
    state = read(out / 'status.json') or dict(started_at=now(), training={}, evaluated=[], errors=[])
    state.update(status='running', pid=os.getpid(), current=None)
    state['errors'] = []
    child = None

    def save():
        state['updated_at'] = now()
        atomic_json(out / 'status.json', state)
        summarize(out, state)

    def stop(signum, frame):
        state['status'] = 'interrupted'
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        save()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def run(command, log, current, env, progress_file=None, item=None):
        nonlocal child
        atomic_json(log.with_suffix('.command.json'), dict(command=command, cwd=str(ROOT), started_at=now()))
        with log.open('a') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state['current'] = dict(current, pid=child.pid, log=str(log), started_at=now())
            save()
            while child.poll() is None:
                if progress_file is not None and item is not None:
                    progress = read(progress_file)
                    if progress:
                        item['progress'] = progress
                save()
                time.sleep(10)
        code = child.returncode
        child = None
        if code:
            raise RuntimeError(f'Child exited {code}; see {log}')
        state['current'] = None
        save()

    env = os.environ.copy()
    for key_name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key_name, None)
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               INTACT_HDF5_STRIDED_READ='1', INTACT_SKIP_UNUSED_PATCH_MEAN='1',
               INTACT_REUSE_ACTION_EMBEDDING='1',
               TORCHINDUCTOR_CACHE_DIR=str(ROOT / '.cache/inductor'),
               TRITON_CACHE_DIR=str(ROOT / '.cache/triton'))
    save()
    try:
        for seed in TRAIN_SEEDS:
            check_inputs(contract)
            name = f'INTACT_4T_S{seed}'
            training = out / 'train' / name
            training.mkdir(parents=True, exist_ok=True)
            item = state['training'].setdefault(str(seed), dict(status='queued', directory=str(training)))
            if not (training / 'COMPLETE.json').exists():
                command = [sys.executable, '-u', str(ROOT / 'src/train_mixed.py'),
                           '--matrix', str(out / 'matrix.single_gpu.json'), '--cell', name,
                           '--datasets', str(ROOT / 'datasets.json'), '--output', str(training)]
                if (training / 'last.ckpt').exists():
                    command.append('--resume')
                elif (training / 'contract.json').exists():
                    if (training / 'progress.json').exists():
                        raise RuntimeError('Interrupted before first checkpoint; preserve files and use a new run directory')
                    command.append('--restart-unstarted')
                item.update(status='training', started_at=now())
                run(command, training / 'training.log', dict(phase='training', train_seed=seed),
                    env, training / 'progress.json', item)
            item['progress'] = read(training / 'progress.json')
            check_inputs(contract)
            run([sys.executable, str(ROOT / 'deployment/audit_trained_cell.py'), '--run', str(training)],
                training / 'audit.log', dict(phase='training_audit', train_seed=seed), env)
            trained_audit = read(training / 'AUDIT.json')
            item.update(status='complete', completed_at=now(), audit=str(training / 'AUDIT.json'),
                        weights_sha256=trained_audit['weights_sha256'])
            save()
            for task in TASKS:
                checkpoint = training / 'exports' / task
                for eval_seed in EVAL_SEEDS:
                    cell = key(seed, task, eval_seed)
                    work = out / 'evaluation' / cell
                    work.mkdir(parents=True, exist_ok=True)
                    output = work / 'result.json'
                    if not output.exists():
                        command = [sys.executable, str(ROOT / 'evaluate.py'), '--checkpoint', str(checkpoint),
                                   '--task', task, '--data-dir', str(ROOT / 'hf/datasets'), '--planner', 'direct',
                                   '--seeds', str(eval_seed), '--episodes', '100', '--gpu', '0', '--output', str(output)]
                        run(command, work / 'evaluate.log', dict(phase='evaluation', cell=cell,
                            train_seed=seed, task=task, eval_seed=eval_seed), env)
                    row = validate_output(output, seed, task, eval_seed, checkpoint=checkpoint)
                    side = read(Path(row['sidecar']))
                    if side['process']['world_py_sha256'] != WORLD_HASH or side['trace_hooks'] or side['eval_spec']['action_scaler'] is not None:
                        raise ValueError('Unexpected evaluator, trace hooks or action scaler')
                    for source, expected_hash in side['imported_sources'].items():
                        if sha256(Path(source)) != expected_hash:
                            raise ValueError(f'Imported evaluation source changed: {source}')
                    # Use the same starts as the completed released-weight baseline.
                    reference = ROOT / 'results/20261203_four_task_direct/cells' / key(3072, task, eval_seed) / 'result.json'
                    reference_row = validate_output(reference, 3072, task, eval_seed)
                    if row['episode_manifest_sha256'] != reference_row['episode_manifest_sha256']:
                        raise ValueError('Evaluation starts differ from the released-weight reproduction')
                    row['weights_sha256'] = item['weights_sha256']
                    state['evaluated'] = [r for r in state['evaluated'] if
                                          (r['train_seed'], r['task'], r['eval_seed']) != (seed, task, eval_seed)]
                    state['evaluated'].append(row)
                    save()
            if sha256(training / 'shared_weights_epoch_1.pt') != item['weights_sha256']:
                raise ValueError('Trained weights changed during evaluation')
        check_inputs(contract)
        if len(state['evaluated']) != 36:
            raise ValueError('Evaluation is incomplete')
        numerics = set()
        for row in state['evaluated']:
            checkpoint = out / 'train' / f"INTACT_4T_S{row['train_seed']}" / 'exports' / row['task']
            validate_output(Path(row['output']), row['train_seed'], row['task'], row['eval_seed'], checkpoint=checkpoint)
            if sha256(checkpoint / 'weights_epoch_1.pt') != row['weights_sha256']:
                raise ValueError('Trained weights changed after evaluation')
            side = read(Path(row['sidecar']))
            numerics.add(json.dumps(side['numerics_start'], sort_keys=True))
        if len(numerics) != 1:
            raise ValueError('Evaluation numerical flags differ across cells')
        atomic_json(out / 'AUDIT.json', dict(status='PASS', audited_at=now(),
                    training_seeds=3, training_steps_per_seed=22782, evaluation_cells=36,
                    episodes=3600, full_training_audits=True, shared_evaluation_starts=True,
                    source_and_weight_hashes_verified=True, zero_search_and_causal_history_verified=True,
                    numerics=json.loads(next(iter(numerics))), single_gpu_adaptation=True))
        state.update(status='complete', finished_at=now(), current=None)
        save()
        atomic_json(out / 'COMPLETE.json', dict(completed_at=now(), training_seeds=3,
                    training_steps_per_seed=22782, evaluation_cells=36, episodes=3600,
                    from_scratch=True, single_gpu_adaptation=True))
    except Exception as exc:
        state['status'] = 'failed'
        state['errors'].append(dict(time=now(), error=repr(exc), current=state.get('current')))
        save()
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
