"""Append two training seeds without changing the active three-seed run."""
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

from training_common import ROOT, TASKS, EVAL_SEEDS, cells
from protocol import validate
from reproduce_training import check_inputs, read
from reproduce_four_task_direct import REFERENCE, atomic_json, key, now, sha256, validate_output
from audit_reproduction import WORLD_HASH

ORIGINAL_SEEDS = (3072, 3073, 3074)
ADDITIONAL_SEEDS = (1895, 921)
ALL_SEEDS = ORIGINAL_SEEDS + ADDITIONAL_SEEDS


def expanded_cells():
    result = cells()
    template = result['INTACT_4T_S3072']
    for seed in ADDITIONAL_SEEDS:
        name = f'INTACT_4T_S{seed}'
        config = dict(template, seed=seed, id=name)
        validate(config)
        if {k for k in template if template[k] != config[k]} != {'seed', 'id'}:
            raise ValueError('Additional seeds must use identical training settings')
        result[name] = config
    return result


def audit_additional(run):
    import audit_trained_cell as auditor
    # Reuse the frozen full-epoch audit with the explicitly extended cell registry.
    auditor.cells = expanded_cells
    return auditor.audit(run)


def aggregate(base, extension):
    rows = base['evaluated'] + extension['evaluated']
    identities = {(r['train_seed'], r['task'], r['eval_seed']) for r in rows}
    if len(identities) != len(rows):
        raise ValueError('Duplicate evaluation cells')
    training = dict(base['training'], **extension['training'])
    tasks, per_seed_rates = [], {}
    for task in TASKS:
        seeds = []
        for seed in ALL_SEEDS:
            selected = [r for r in rows if r['train_seed'] == seed and r['task'] == task]
            if len(selected) == len(EVAL_SEEDS):
                successes = sum(r['successes'] for r in selected)
                rate = 100 * successes / 300
                per_seed_rates[task, seed] = rate
                seeds.append(dict(train_seed=seed, successes=successes, episodes=300, success_rate=rate))
        item = dict(task=task, per_training_seed=seeds,
                    completed_episodes=sum(r['episodes'] for r in rows if r['task'] == task),
                    planned_episodes=1500, reference_three_seeds=REFERENCE[task])
        if len(seeds) == 5:
            item.update(mean=statistics.mean(r['success_rate'] for r in seeds),
                        sd=statistics.stdev(r['success_rate'] for r in seeds))
        original = [r['success_rate'] for r in seeds if r['train_seed'] in ORIGINAL_SEEDS]
        if len(original) == 3:
            item['original_three'] = dict(mean=statistics.mean(original), sd=statistics.stdev(original))
        tasks.append(item)
    macro = None
    if len(per_seed_rates) == len(TASKS) * len(ALL_SEEDS):
        values = [statistics.mean(per_seed_rates[task, seed] for task in TASKS) for seed in ALL_SEEDS]
        macro = dict(mean=statistics.mean(values), sd=statistics.stdev(values), per_training_seed=values)
    return dict(training=training, tasks=tasks, macro=macro, completed_eval_cells=len(rows),
                completed_episodes=sum(r['episodes'] for r in rows))


def write_summary(out, base_dir, state):
    base = read(base_dir / 'status.json')
    result = aggregate(base, state)
    result.update(status=state['status'], updated_at=now(), pid=os.getpid(),
                  phase=state.get('phase'), train_seeds=list(ALL_SEEDS),
                  planned_eval_cells=60, planned_episodes=6000, base_run=str(base_dir),
                  current=base.get('current') if state.get('phase') == 'waiting_original_three' else state.get('current'),
                  errors=state['errors'], base_errors=base['errors'])
    atomic_json(out / 'summary.json', result)
    lines = ['# INTACT+SADL 五种子训练与推理验证', '',
             f"状态：{state['status']}；训练种子：3072、3073、3074、1895、921。", '',
             f"训练完成 {sum(r.get('status') == 'complete' for r in result['training'].values())}/5；推理完成 {result['completed_eval_cells']}/60 组（{result['completed_episodes']}/6000 episodes）。", '',
             '单卡 batch=256，accumulation=1；每个种子从随机初始化训练完整 1 epoch（22,782 更新）。',
             '1895、921 仅改变 seed 和运行 ID，其他训练及评测设置与原三个种子一致。',
             '现有三种子运行继续原样执行；其全部训练和评测完成后，自动依次执行 1895、921。', '',
             '| Task | 已评测 episodes | 五种子 mean ± SD (%) | 原三种子 mean ± SD (%) | 官方三种子参考 (%) |',
             '|---|---:|---:|---:|---:|']
    for row in result['tasks']:
        observed = f"{row['mean']:.2f} ± {row['sd']:.2f}" if 'mean' in row else '待完成'
        original = row.get('original_three')
        original_text = f"{original['mean']:.2f} ± {original['sd']:.2f}" if original else '待完成'
        ref = row['reference_three_seeds']
        lines.append(f"| {row['task']} | {row['completed_episodes']}/1500 | {observed} | {original_text} | {ref['mean']:.2f} ± {ref['sd']:.2f} |")
    if result['macro']:
        macro = result['macro']
        lines.append(f"| Macro | 6000/6000 | {macro['mean']:.2f} ± {macro['sd']:.2f} | 见原三种子报告 | 94.78 ± 0.35 |")
    lines += ['', '标准差按训练种子计算。官方参考只有三个种子；五种子统计另列，不混用统计总体。', '',
              '| Training seed | 阶段 | 更新数 |', '|---|---|---:|']
    for seed in ALL_SEEDS:
        item = result['training'].get(str(seed), {})
        step = (item.get('progress') or {}).get('step', 0)
        lines.append(f"| {seed} | {item.get('status', 'queued')} | {step}/22782 |")
    lines += ['', '每个训练种子 × 四任务 × 评测种子 0/1/42 × 100 episodes；Direct、FP32、solver batch=1。',
              '使用最终训练权重和与发布权重复现相同的评测起点；保留因果历史、零搜索及完整性审计。',
              f'原三个种子目录：`{base_dir}`。新增两个种子：本目录 `train/` 与 `evaluation/`。', '']
    temporary = out / 'RESULTS.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(out / 'RESULTS.md')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit-run', type=Path)
    args = parser.parse_args()
    if args.audit_run:
        print(json.dumps(audit_additional(args.audit_run.resolve()), indent=2))
        return
    if args.base is None or args.output is None:
        parser.error('--base and --output are required')
    base_dir, out = args.base.resolve(), args.output.resolve()
    if base_dir == out:
        raise ValueError('The extension must have its own output directory')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'runner.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base_contract = read(base_dir / 'provenance.json')
    if base_contract['train_seeds'] != list(ORIGINAL_SEEDS) or base_contract['cells'] != cells():
        raise ValueError('Unexpected original training plan')
    contract = dict(base_run=str(base_dir), base_provenance_sha256=sha256(base_dir / 'provenance.json'),
                    source_hashes=dict(base_contract['source_hashes']), datasets=base_contract['datasets'],
                    cells=expanded_cells(), train_seeds=list(ALL_SEEDS), additional_seeds=list(ADDITIONAL_SEEDS),
                    eval_seeds=list(EVAL_SEEDS), planned_eval_cells=60, planned_episodes=6000,
                    episodes_per_cell=100, planner='direct', from_scratch=True)
    own_path = str(Path(__file__).resolve().relative_to(ROOT))
    contract['source_hashes'][own_path] = sha256(Path(__file__).resolve())
    existing = read(out / 'provenance.json')
    if existing is not None and existing != contract:
        raise ValueError('Refusing resume with changed extension inputs')
    check_inputs(contract)
    atomic_json(out / 'provenance.json', contract)
    atomic_json(out / 'matrix.single_gpu.json', expanded_cells())
    state = read(out / 'status.json') or dict(started_at=now(), training={
        str(seed): dict(status='queued', directory=str(out / 'train' / f'INTACT_4T_S{seed}'))
        for seed in ADDITIONAL_SEEDS}, evaluated=[], errors=[])
    state.update(status='running', pid=os.getpid(), phase='waiting_original_three', current=None)
    state['errors'] = []
    child = None

    def save():
        state['updated_at'] = now()
        atomic_json(out / 'status.json', state)
        write_summary(out, base_dir, state)

    def stop(signum, frame):
        state['status'] = 'interrupted'
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        save()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def run(command, log, current, env, item=None):
        nonlocal child
        atomic_json(log.with_suffix('.command.json'), dict(command=command, cwd=str(ROOT), started_at=now()))
        state['phase'] = current['phase']
        with log.open('a') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state['current'] = dict(current, pid=child.pid, log=str(log), started_at=now())
            save()
            while child.poll() is None:
                if item is not None:
                    progress = read(Path(item['directory']) / 'progress.json')
                    if progress:
                        item['progress'] = progress
                save()
                time.sleep(10)
        code, child = child.returncode, None
        if code:
            raise RuntimeError(f'Child exited {code}; see {log}')
        state['current'] = None
        save()

    env = os.environ.copy()
    for name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               INTACT_HDF5_STRIDED_READ='1', INTACT_SKIP_UNUSED_PATCH_MEAN='1',
               INTACT_REUSE_ACTION_EMBEDDING='1',
               TORCHINDUCTOR_CACHE_DIR=str(ROOT / '.cache/inductor'),
               TRITON_CACHE_DIR=str(ROOT / '.cache/triton'))
    save()
    try:
        while True:
            base = read(base_dir / 'status.json')
            if base['status'] == 'complete' and (base_dir / 'COMPLETE.json').exists():
                break
            if base['status'] in ('failed', 'interrupted'):
                raise RuntimeError(f"Original three-seed run needs attention: {base['status']}")
            save()
            time.sleep(10)
        check_inputs(contract)
        for seed in ADDITIONAL_SEEDS:
            name = f'INTACT_4T_S{seed}'
            training = out / 'train' / name
            training.mkdir(parents=True, exist_ok=True)
            item = state['training'][str(seed)]
            if not (training / 'COMPLETE.json').exists():
                command = [sys.executable, '-u', str(ROOT / 'src/train_mixed.py'),
                           '--matrix', str(out / 'matrix.single_gpu.json'), '--cell', name,
                           '--datasets', str(ROOT / 'datasets.json'), '--output', str(training)]
                if (training / 'last.ckpt').exists():
                    command.append('--resume')
                elif (training / 'contract.json').exists():
                    if (training / 'progress.json').exists():
                        raise RuntimeError('Interrupted before first checkpoint; preserve the partial run')
                    command.append('--restart-unstarted')
                item.update(status='training', started_at=now())
                run(command, training / 'training.log', dict(phase='training', train_seed=seed), env, item)
            item['progress'] = read(training / 'progress.json')
            check_inputs(contract)
            run([sys.executable, str(Path(__file__).resolve()), '--audit-run', str(training)],
                training / 'audit.log', dict(phase='training_audit', train_seed=seed), env)
            audit = read(training / 'AUDIT.json')
            item.update(status='complete', completed_at=now(), weights_sha256=audit['weights_sha256'])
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
                        raise ValueError('Unexpected evaluation source, hooks or scaler')
                    for source, expected in side['imported_sources'].items():
                        if sha256(Path(source)) != expected:
                            raise ValueError(f'Imported source changed: {source}')
                    reference = ROOT / 'results/20261203_four_task_direct/cells' / key(3072, task, eval_seed) / 'result.json'
                    if row['episode_manifest_sha256'] != validate_output(reference, 3072, task, eval_seed)['episode_manifest_sha256']:
                        raise ValueError('Evaluation starts differ from the released-weight reproduction')
                    row['weights_sha256'] = item['weights_sha256']
                    state['evaluated'] = [r for r in state['evaluated'] if
                                          (r['train_seed'], r['task'], r['eval_seed']) != (seed, task, eval_seed)]
                    state['evaluated'].append(row)
                    save()
            check_inputs(contract)
        base = read(base_dir / 'status.json')
        combined = aggregate(base, state)
        if combined['completed_eval_cells'] != 60 or combined['completed_episodes'] != 6000:
            raise ValueError('Five-seed evaluation is incomplete')
        numerics = set()
        for row in base['evaluated'] + state['evaluated']:
            root = base_dir if row['train_seed'] in ORIGINAL_SEEDS else out
            checkpoint = root / 'train' / f"INTACT_4T_S{row['train_seed']}" / 'exports' / row['task']
            validate_output(Path(row['output']), row['train_seed'], row['task'], row['eval_seed'], checkpoint=checkpoint)
            if sha256(checkpoint / 'weights_epoch_1.pt') != row['weights_sha256']:
                raise ValueError('Trained weights changed after evaluation')
            numerics.add(json.dumps(read(Path(row['sidecar']))['numerics_start'], sort_keys=True))
        if len(numerics) != 1:
            raise ValueError('Evaluation numerical flags differ')
        atomic_json(out / 'AUDIT.json', dict(status='PASS', audited_at=now(), train_seeds=list(ALL_SEEDS),
                    training_steps_per_seed=22782, evaluation_cells=60, episodes=6000,
                    source_and_weight_hashes_verified=True, full_epoch_audits=True,
                    shared_evaluation_starts=True, numerics=json.loads(next(iter(numerics)))))
        state.update(status='complete', phase='complete', finished_at=now(), current=None)
        save()
        atomic_json(out / 'COMPLETE.json', dict(completed_at=now(), train_seeds=list(ALL_SEEDS),
                    evaluation_cells=60, episodes=6000, from_scratch=True))
    except Exception as exc:
        state['status'] = 'failed'
        state['errors'].append(dict(time=now(), error=repr(exc), current=state.get('current')))
        save()
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
