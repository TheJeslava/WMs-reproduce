"""Run two independent seed workflows concurrently, with a barrier between pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

from training_common import ROOT, TASKS, EVAL_SEEDS
from extend_training_seeds import ALL_SEEDS, ORIGINAL_SEEDS, expanded_cells, aggregate
from reproduce_training import check_inputs, read
from reproduce_four_task_direct import atomic_json, key, now, sha256, validate_output
from audit_reproduction import WORLD_HASH

PAIRS = ((3072, 1895), (921, 3073), (3074,))


def identity(pid):
    try:
        root = Path(f'/proc/{pid}')
        fields = (root / 'stat').read_text().split()
        if fields[2] == 'Z':
            return None
        return dict(pid=pid, start_ticks=fields[21],
                    argv=(root / 'cmdline').read_bytes().decode().rstrip('\0').split('\0'))
    except FileNotFoundError:
        return None


def live(record):
    actual = identity(record['pid'])
    return actual is not None and actual['start_ticks'] == record['start_ticks'] and actual['argv'] == record['argv']


def preserve_initial_batch(run):
    first, initial = run / 'first_batch_rank0.json', run / 'first_batch.initial.json'
    if first.exists() and not initial.exists():
        atomic_json(initial, read(first))


def restore_initial_batch(run):
    # The official resume path overwrites this audit file with the resumed batch.
    first, initial = run / 'first_batch_rank0.json', run / 'first_batch.initial.json'
    if initial.exists() and read(first) != read(initial):
        backup = run / f"first_batch.resume.{sha256(first)[:12]}.json"
        atomic_json(backup, read(first))
        atomic_json(first, read(initial))


def report(out, state):
    original = dict(training={k: v for k, v in state['training'].items() if int(k) in ORIGINAL_SEEDS},
                    evaluated=[r for r in state['evaluated'] if r['train_seed'] in ORIGINAL_SEEDS])
    added = dict(training={k: v for k, v in state['training'].items() if int(k) not in ORIGINAL_SEEDS},
                 evaluated=[r for r in state['evaluated'] if r['train_seed'] not in ORIGINAL_SEEDS])
    result = aggregate(original, added)
    result.update(status=state['status'], updated_at=now(), pid=state['pid'],
                  pairs=[list(x) for x in PAIRS], active_pair=state.get('active_pair'),
                  planned_eval_cells=60, planned_episodes=6000, errors=state['errors'])
    atomic_json(out / 'summary.json', result)
    lines = ['# INTACT+SADL 成对并行训练与推理验证', '',
             f"状态：{state['status']}；当前组：{state.get('active_pair')}。", '',
             '执行顺序：(3072, 1895) 并行 → (921, 3073) 并行 → 3074。',
             '每一路独立完成训练、审计和四任务推理；同组两路全部完成后进入下一组。',
             '同一张 RTX 4090；每路 batch=256、accumulation=1、完整 1 epoch（22,782 更新）。',
             '新启动的进程使用 expandable_segments 显存分配；训练目标和全局统计总体保持不变。', '',
             '| Seed | 阶段 | 训练更新 | 已验证组数 |', '|---|---|---:|---:|']
    for seed in (3072, 1895, 921, 3073, 3074):
        item = state['training'][str(seed)]
        step = (item.get('progress') or {}).get('step', 0)
        done = sum(r['train_seed'] == seed for r in state['evaluated'])
        lines.append(f"| {seed} | {item['status']} | {step}/22782 | {done}/12 |")
    lines += ['', '| Task | 已验证 episodes | 五种子 mean ± SD (%) | 原三种子 mean ± SD (%) |',
              '|---|---:|---:|---:|']
    for row in result['tasks']:
        value = f"{row['mean']:.2f} ± {row['sd']:.2f}" if 'mean' in row else '待完成'
        original = row.get('original_three')
        text = f"{original['mean']:.2f} ± {original['sd']:.2f}" if original else '待完成'
        lines.append(f"| {row['task']} | {row['completed_episodes']}/1500 | {value} | {text} |")
    if result['macro']:
        macro = result['macro']
        lines.append(f"| Macro | 6000/6000 | {macro['mean']:.2f} ± {macro['sd']:.2f} | 另见三种子统计 |")
    lines += ['', '推理：每个训练种子 × 四任务 × 评测种子 0/1/42 × 100 episodes；Direct、FP32、solver batch=1。',
              '所有训练目录保留原位置，见 status.json；不按测试成功率挑选检查点。',
              '并行墙钟耗时不能直接与先前串行速度比较，也不保证总耗时缩短。', '']
    temporary = out / 'RESULTS.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(out / 'RESULTS.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--extension', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adopt-3072', type=int)
    args = parser.parse_args()
    base, extension, out = args.base.resolve(), args.extension.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'runner.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base_contract = read(base / 'provenance.json')
    check_inputs(base_contract)
    probe_path = ROOT / 'runs/batch256_concurrent_probe_20261203/verification.json'
    if read(probe_path)['status'] != 'PASS':
        raise ValueError('Concurrent full-batch probe did not pass')
    roots = {str(seed): str((base if seed in ORIGINAL_SEEDS else extension) / 'train' / f'INTACT_4T_S{seed}')
             for seed in ALL_SEEDS}
    sources = dict(base_contract['source_hashes'])
    for path in [Path(__file__).resolve(), ROOT / 'deployment/extend_training_seeds.py']:
        sources[str(path.relative_to(ROOT))] = sha256(path)
    contract = dict(source_hashes=sources, datasets=base_contract['datasets'],
                    cells=expanded_cells(), pairs=[list(x) for x in PAIRS],
                    training_directories=roots, base_run=str(base), extension_run=str(extension),
                    base_provenance_sha256=sha256(base / 'provenance.json'),
                    concurrent_probe_sha256=sha256(probe_path), global_batch_per_process=256,
                    accumulation=1, new_process_allocator='expandable_segments:True',
                    evaluation_cells=60, evaluation_episodes=6000)
    previous = read(out / 'provenance.json')
    if previous is not None and previous != contract:
        raise ValueError('Refusing resume with changed paired-run inputs')
    atomic_json(out / 'provenance.json', contract)
    atomic_json(out / 'matrix.single_gpu.json', expanded_cells())
    state = read(out / 'status.json')
    if state is None:
        old_base, old_extra = read(base / 'status.json'), read(extension / 'status.json')
        state = dict(started_at=now(), training={str(seed): dict(status='queued', directory=roots[str(seed)])
                     for seed in ALL_SEEDS}, evaluated=old_base['evaluated'] + old_extra['evaluated'], errors=[])
        if args.adopt_3072 is None:
            raise ValueError('Initial transition requires --adopt-3072')
        record = identity(args.adopt_3072)
        if record is None or str(ROOT / 'src/train_mixed.py') not in record['argv'] or roots['3072'] not in record['argv']:
            raise ValueError('Cannot adopt the expected seed-3072 training process')
        state['training']['3072']['current'] = dict(record, phase='training', adopted=True)
    state.update(status='running', pid=os.getpid())
    state['errors'] = []
    guard = threading.RLock()
    stop_event = threading.Event()
    owned = {}

    def save():
        with guard:
            state['updated_at'] = now()
            atomic_json(out / 'status.json', state)
            report(out, state)

    def update(seed, **values):
        with guard:
            state['training'][str(seed)].update(values)
            save()

    def stop(signum, frame):
        stop_event.set()
        with guard:
            state['status'] = 'interrupted'
            for item in state['training'].values():
                current = item.get('current')
                if current and live(current):
                    os.killpg(current['pid'], signal.SIGTERM)
            save()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    env = os.environ.copy()
    for name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               INTACT_HDF5_STRIDED_READ='1', INTACT_SKIP_UNUSED_PATCH_MEAN='1',
               INTACT_REUSE_ACTION_EMBEDDING='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               TORCHINDUCTOR_CACHE_DIR=str(ROOT / '.cache/inductor'),
               TRITON_CACHE_DIR=str(ROOT / '.cache/triton'))

    def run_stage(seed, phase, command, log, artifact, **details):
        with guard:
            previous = state['training'][str(seed)].get('current')
        process = None
        if previous and live(previous):
            if previous['phase'] != phase:
                raise ValueError(f'Active stage differs for seed {seed}')
            current = previous
        else:
            atomic_json(log.with_suffix('.command.json'), dict(command=command, cwd=str(ROOT),
                        started_at=now(), allocator=env['PYTORCH_CUDA_ALLOC_CONF']))
            with log.open('a') as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            record = identity(process.pid)
            if record is None:
                raise RuntimeError(f'Child exited immediately: {log}')
            current = dict(record, phase=phase, adopted=False, log=str(log), started_at=now(), **details)
            with guard:
                owned[seed] = process
        update(seed, status=phase, current=current)
        while process.poll() is None if process is not None else live(current):
            if stop_event.is_set():
                raise RuntimeError('Paired workflow interrupted')
            training = Path(roots[str(seed)])
            preserve_initial_batch(training)
            progress = read(training / 'progress.json')
            if progress:
                update(seed, progress=progress)
            else:
                save()
            time.sleep(10)
        if process is not None and process.returncode != 0:
            raise RuntimeError(f'Seed {seed} {phase} exited {process.returncode}: {log}')
        if not artifact.exists():
            raise RuntimeError(f'Seed {seed} {phase} exited without {artifact}')
        with guard:
            owned.pop(seed, None)
        update(seed, current=None)

    def seed_workflow(seed):
        try:
            check_inputs(contract)
            training = Path(roots[str(seed)])
            training.mkdir(parents=True, exist_ok=True)
            preserve_initial_batch(training)
            if not (training / 'COMPLETE.json').exists():
                command = [sys.executable, '-u', str(ROOT / 'src/train_mixed.py'),
                           '--matrix', str(out / 'matrix.single_gpu.json'), '--cell', f'INTACT_4T_S{seed}',
                           '--datasets', str(ROOT / 'datasets.json'), '--output', str(training)]
                if (training / 'last.ckpt').exists():
                    command.append('--resume')
                elif (training / 'contract.json').exists():
                    with guard:
                        active = state['training'][str(seed)].get('current')
                    if not active or not live(active):
                        if (training / 'progress.json').exists():
                            raise RuntimeError('No saved checkpoint; preserve the partial run before restarting')
                        command.append('--restart-unstarted')
                run_stage(seed, 'training', command, training / 'training.log', training / 'COMPLETE.json')
            preserve_initial_batch(training)
            restore_initial_batch(training)
            check_inputs(contract)
            run_stage(seed, 'training_audit', [sys.executable, str(ROOT / 'deployment/extend_training_seeds.py'),
                      '--audit-run', str(training)], training / 'paired_audit.log', training / 'AUDIT.json')
            audited = read(training / 'AUDIT.json')
            update(seed, training_complete=True, weights_sha256=audited['weights_sha256'],
                   progress=read(training / 'progress.json'))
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
                        run_stage(seed, 'evaluation', command, work / 'evaluate.log', output,
                                  cell=cell, task=task, eval_seed=eval_seed)
                    row = validate_output(output, seed, task, eval_seed, checkpoint=checkpoint)
                    side = read(Path(row['sidecar']))
                    if side['process']['world_py_sha256'] != WORLD_HASH or side['trace_hooks'] or side['eval_spec']['action_scaler'] is not None:
                        raise ValueError('Unexpected evaluation code, hooks or scaler')
                    for path, expected in side['imported_sources'].items():
                        if sha256(Path(path)) != expected:
                            raise ValueError(f'Imported source changed: {path}')
                    reference = ROOT / 'results/20261203_four_task_direct/cells' / key(3072, task, eval_seed) / 'result.json'
                    if row['episode_manifest_sha256'] != validate_output(reference, 3072, task, eval_seed)['episode_manifest_sha256']:
                        raise ValueError('Evaluation starts differ from the released-weight reproduction')
                    row['weights_sha256'] = audited['weights_sha256']
                    with guard:
                        state['evaluated'] = [r for r in state['evaluated'] if
                            (r['train_seed'], r['task'], r['eval_seed']) != (seed, task, eval_seed)]
                        state['evaluated'].append(row)
                        save()
            if sha256(training / 'shared_weights_epoch_1.pt') != audited['weights_sha256']:
                raise ValueError('Weights changed during evaluation')
            check_inputs(contract)
            update(seed, status='complete', completed_at=now(), current=None)
        except Exception as exc:
            with guard:
                state['training'][str(seed)]['status'] = 'failed'
                state['errors'].append(dict(seed=seed, time=now(), error=repr(exc)))
                state['status'] = 'running_with_errors'
                save()
            traceback.print_exc()
            raise

    save()
    try:
        for pair in PAIRS:
            with guard:
                state['active_pair'] = list(pair)
                save()
            errors = []
            with ThreadPoolExecutor(max_workers=len(pair)) as pool:
                futures = [pool.submit(seed_workflow, seed) for seed in pair
                           if state['training'][str(seed)]['status'] != 'complete']
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:
                        errors.append(repr(exc))
            if errors:
                raise RuntimeError(f'Pair failed; later pairs were not started: {errors}')
        check_inputs(contract)
        if len(state['evaluated']) != 60:
            raise ValueError('Evaluation is incomplete')
        numerics = set()
        for row in state['evaluated']:
            checkpoint = Path(roots[str(row['train_seed'])]) / 'exports' / row['task']
            validate_output(Path(row['output']), row['train_seed'], row['task'], row['eval_seed'], checkpoint=checkpoint)
            if sha256(checkpoint / 'weights_epoch_1.pt') != row['weights_sha256']:
                raise ValueError('Weights changed after evaluation')
            numerics.add(json.dumps(read(Path(row['sidecar']))['numerics_start'], sort_keys=True))
        if len(numerics) != 1:
            raise ValueError('Evaluation numerics differ across cells')
        atomic_json(out / 'AUDIT.json', dict(status='PASS', audited_at=now(),
                    pairs=[list(x) for x in PAIRS], train_seeds=list(ALL_SEEDS),
                    training_steps_per_seed=22782, evaluation_cells=60, episodes=6000,
                    source_and_weight_hashes_verified=True, full_epoch_audits=True,
                    shared_evaluation_starts=True, numerics=json.loads(next(iter(numerics)))))
        with guard:
            state.update(status='complete', active_pair=None, finished_at=now())
            save()
        atomic_json(out / 'COMPLETE.json', dict(completed_at=now(), train_seeds=list(ALL_SEEDS),
                    evaluation_cells=60, episodes=6000, from_scratch=True))
    except Exception as exc:
        with guard:
            state['status'] = 'failed'
            state['errors'].append(dict(time=now(), error=repr(exc)))
            save()
        raise


if __name__ == '__main__':
    main()
