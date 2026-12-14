"""Audit completed official four-task Direct evaluations and compare published counts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from reproduce_four_task_direct import (EVAL_SEEDS, REFERENCE, ROOT, TASKS, TRAIN_SEEDS,
                                        atomic_json, key, now, sha256, validate_output)

WORLD_HASH = '39318b81ed151d8556d8540f460a63eedaed0ce4b2211ce0af9f8200e7d83bde'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    summary = json.loads((out/'summary.json').read_text())
    while args.wait and summary['status'] == 'running':
        time.sleep(20)
        summary = json.loads((out/'summary.json').read_text())
    if summary['status'] != 'complete' or summary['completed_episodes'] != 3600:
        raise RuntimeError('The 3600-episode run is not complete')
    contract = json.loads((out/'contract.json').read_text())
    inputs = json.loads((out/'input_artifacts.json').read_text())
    for relative, expected in contract['checkpoint_hashes'].items():
        if sha256(ROOT/relative) != expected:
            raise RuntimeError(f'Checkpoint changed during run: {relative}')
    for record in inputs['checkpoint_companions']:
        if sha256(ROOT/record['path']) != record['sha256']:
            raise RuntimeError(f"Checkpoint configuration changed: {record['path']}")
    for record in inputs['datasets']:
        path = Path(record['path'])
        stat = path.stat()
        if str(path.resolve()) != record['resolved'] or stat.st_size != record['bytes'] or stat.st_mtime_ns != record['mtime_ns']:
            raise RuntimeError(f'Dataset identity changed: {path}')
    for relative, expected in contract['source_hashes'].items():
        if sha256(ROOT/relative) != expected:
            raise RuntimeError(f'Source changed during run: {relative}')
    manifests = defaultdict(set)
    numerics = set()
    rows = []
    for train_seed in TRAIN_SEEDS:
        for task in TASKS:
            for eval_seed in EVAL_SEEDS:
                output = out/'cells'/key(train_seed, task, eval_seed)/'result.json'
                row = validate_output(output, train_seed, task, eval_seed)
                side = json.loads(Path(row['sidecar']).read_text())
                if side['process']['world_py_sha256'] != WORLD_HASH:
                    raise RuntimeError('World evaluator fingerprint differs from official fingerprint')
                if side['trace_hooks'] or side['eval_spec']['action_scaler'] is not None:
                    raise RuntimeError('Unexpected tracing/scaler override')
                for path, expected in side['imported_sources'].items():
                    if sha256(Path(path)) != expected:
                        raise RuntimeError(f'Imported source hash differs: {path}')
                manifests[task, eval_seed].add(row['episode_manifest_sha256'])
                numerics.add(json.dumps(side['numerics_start'], sort_keys=True))
                rows.append(row)
    if any(len(values) != 1 for values in manifests.values()):
        raise RuntimeError('Dataset starts differ across training seeds')
    if len(numerics) != 1:
        raise RuntimeError('Numerical backend flags differ across runs')
    comparisons = []
    for task in TASKS:
        for i, seed in enumerate(TRAIN_SEEDS):
            actual = sum(row['successes'] for row in rows if row['task'] == task and row['train_seed'] == seed)
            expected = REFERENCE[task]['train_seed_successes'][i]
            comparisons.append(dict(task=task, train_seed=seed, successes=actual, episodes=300,
                                    published_successes=expected, difference=actual-expected,
                                    exact_match=actual == expected))
    result = dict(status='PASS', audited_at=now(), cells=36, episodes=3600,
                  official_world_fingerprint_verified=True, imported_sources_verified=True,
                  checkpoint_hashes_verified=True, checkpoint_companions_verified=True,
                  dataset_size_mtime_identity_verified=True,
                  shared_start_manifests_verified=True, numerics_consistent=True,
                  zero_search_and_causal_history_verified=True,
                  all_published_counts_match=all(row['exact_match'] for row in comparisons),
                  comparisons=comparisons, numerics=json.loads(next(iter(numerics))),
                  macro=summary['macro'])
    atomic_json(out/'audit.json', result)
    lines = ['# INTACT+SADL 四任务 Direct 复现审计', '',
             '36 个评测单元、3,600 episodes 已完成。', '',
             f"官方各训练种子的成功数是否全部一致：**{'是' if result['all_published_counts_match'] else '否，见下表'}**。", '',
             '| Task | Training seed | Reproduced successes / 300 | Published successes / 300 | Difference |',
             '|---|---:|---:|---:|---:|']
    for row in comparisons:
        lines.append(f"| {row['task']} | {row['train_seed']} | {row['successes']} | {row['published_successes']} | {row['difference']:+d} |")
    macro = summary['macro']
    lines += ['', f"本机 Macro：**{macro['mean']:.2f} ± {macro['sd']:.2f}%**；论文：94.78 ± 0.35%。", '',
              '已核对：官方评测器指纹、原样源码、12 份权重与 48 份配套配置的哈希、',
              '所有逐 episode 记录、训练种子间一致的起点和目标、',
              '一致的默认数值后端、零候选搜索、严格因果动作历史。', '',
              '数据集核对路径、文件大小和修改时间；未对全部数据执行内容哈希。', '',
              '本次只复现已发布四任务联合模型的 Direct 主结果，没有进行重新训练；',
              'Guarded A 与单任务模型的表格行不在本次统计范围。', '']
    (out/'AUDIT.md').write_text('\n'.join(lines))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
