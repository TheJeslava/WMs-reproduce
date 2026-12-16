#!/usr/bin/env python3
"""Archive epoch training state and record live AntMaze training health."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def collect(run, supervisor_pid):
    now = time.time()
    alerts = []
    archived = []
    for epoch in range(1, 6):
        model = run / f'ant_hjepa_l3_epoch_{epoch}_object.ckpt'
        checkpoint = run / 'lightning_resume/last.ckpt'
        archive = run / 'epoch_archives' / f'epoch_{epoch:04d}'
        if model.exists() and now - model.stat().st_mtime > 5:
            archive.mkdir(parents=True, exist_ok=True)
            target = archive / 'training_state.ckpt'
            if not target.exists() and checkpoint.exists():
                # ResumeCheckpoint executes immediately before ModelObjectCallBack.
                # Once a new training checkpoint is written we cannot claim it
                # is the state of an earlier epoch.
                if abs(checkpoint.stat().st_mtime - model.stat().st_mtime) < 20:
                    tmp = target.with_suffix('.tmp')
                    shutil.copy2(checkpoint, tmp)
                    tmp.replace(target)
                else:
                    alerts.append(f'epoch {epoch}: full-state archival window missed')
            for name in ('config.yaml', 'normalizer.pt'):
                if not (archive / name).exists():
                    shutil.copy2(run / name, archive / name)
            link = archive / 'model_object.ckpt'
            if not link.exists():
                link.symlink_to(model.resolve())
            archived.append(epoch)

    latest = {}
    nonfinite = []
    epoch_stats = {}
    csv_paths = sorted(run.glob('spt/runs/*/*/*/metrics.csv'))
    for path in csv_paths:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                step = int(float(row.get('step') or 0))
                for key, raw in row.items():
                    if raw is None or key is None or raw == '':
                        continue
                    try:
                        value = float(raw)
                    except ValueError:
                        continue
                    if not math.isfinite(value):
                        nonfinite.append({'step': step, 'metric': key})
                        continue
                    latest[key] = value
                if row.get('fit/loss'):
                    epoch = int(float(row.get('epoch') or 0)) + 1
                    stats = epoch_stats.setdefault(str(epoch), {})
                    for key, raw in row.items():
                        if key and raw and key.startswith('fit/') and ('loss' in key or 'nll' in key):
                            value = float(raw)
                            if math.isfinite(value):
                                item = stats.setdefault(key, {'sum': 0., 'count': 0, 'last': value})
                                item['sum'] += value
                                item['count'] += 1
                                item['last'] = value
    epoch_means = {epoch: {key: {'mean_of_logged_batches': x['sum']/x['count'],
                                'last': x['last'], 'logged_batches': x['count']}
                          for key, x in stats.items()} for epoch, stats in epoch_stats.items()}
    evals = {}
    for epoch in range(1, 6):
        folder = run / f'planning_eval/epoch_{epoch:04d}'
        chunks = list((folder / 'chunks').glob('tasks_*.json'))
        successes = []
        for path in chunks:
            payload = json.loads(path.read_text())
            successes.extend(payload.get('episode_successes', []))
        evals[str(epoch)] = {'tasks_finished': len(successes),
                            'successes': sum(bool(x) for x in successes),
                            'metrics_ready': (folder / 'metrics.yaml').exists(),
                            'model_checkpoint_ready': (run / f'ant_hjepa_l3_epoch_{epoch}_object.ckpt').exists(),
                            'full_checkpoint_archived': (run / f'epoch_archives/epoch_{epoch:04d}/training_state.ckpt').exists()}
    disk_free = shutil.disk_usage(run).free
    if disk_free < 5_000_000_000:
        alerts.append('less than 5 GB disk space remains')
    if nonfinite:
        alerts.append('nonfinite training values were logged')
    log = ROOT / 'pipeline_antmaze.log'
    log_age = now-log.stat().st_mtime
    if log_age > 900:
        alerts.append('training/evaluation log has not changed for 15 minutes')
    try:
        os.kill(supervisor_pid, 0)
        alive = Path(f'/proc/{supervisor_pid}/stat').read_text().split(') ', 1)[1][0] != 'Z'
    except ProcessLookupError:
        alive = False
    completed = all(x['tasks_finished'] == 100 and x['metrics_ready'] and x['model_checkpoint_ready']
                    and x['full_checkpoint_archived']
                    for x in evals.values())
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                          '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    state = {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'supervisor_alive': alive,
             'all_epochs_and_evaluations_complete': completed,
             'gpu': gpu, 'free_disk_bytes': disk_free, 'log_age_seconds': round(log_age),
             'latest_logged_metrics': latest, 'epochs': evals, 'alerts': alerts,
             'nonfinite_metrics': nonfinite[-20:], 'csv_files': [str(x) for x in csv_paths]}
    atomic_json(run/'monitor_status.json', state)
    atomic_json(run/'epoch_loss_summary.json', epoch_means)
    report = [
        '# AntMaze training progress', '',
        f"Updated: {state['time']}", '',
        f"Latest logged training step: {int(latest.get('step', 0)) + 1}; epoch: {int(latest.get('epoch', 0)) + 1}/5.",
        f"GPU: {gpu}. Free disk: {disk_free / 1e9:.1f} GB.", '',
        '| Epoch | Model checkpoint | Full training state | Evaluation tasks | Successes |',
        '| --- | --- | --- | --- | --- |',
    ]
    for epoch, entry in evals.items():
        report.append(f"| {epoch} | {entry['model_checkpoint_ready']} | {entry['full_checkpoint_archived']} | {entry['tasks_finished']}/100 | {entry['successes']} |")
    report.extend(['', 'Training metrics: `epoch_loss_summary.json` and the CSV files under `spt/runs/`.',
                   'Per-task planning results: `planning_eval/epoch_NNNN/chunks/`.',
                   'Per-epoch archived state: `epoch_archives/epoch_NNNN/`.', '',
                   'Alerts: ' + ('; '.join(alerts) if alerts else 'none')])
    (run/'PROGRESS.md').write_text('\n'.join(report) + '\n')
    for epoch in archived:
        atomic_json(run/f'epoch_archives/epoch_{epoch:04d}/loss_summary.json', epoch_means.get(str(epoch), {}))
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--supervisor-pid', type=int, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    run = Path(os.environ.get('HJEPA_HOME', ROOT/'data'))/'ckpts/ant/ant_hjepa_l3/seed42'
    supervisor_pid = args.supervisor_pid
    last_restart = 0
    while True:
        try:
            state = collect(run, supervisor_pid)
            print(json.dumps({k: state[k] for k in ('time', 'supervisor_alive', 'epochs', 'alerts')}, ensure_ascii=False), flush=True)
            if args.once or (state['all_epochs_and_evaluations_complete'] and not state['supervisor_alive']):
                if state['all_epochs_and_evaluations_complete']:
                    atomic_json(run/'COMPLETED.json', state)
                break
            if not state['supervisor_alive'] and not (run/'PAUSE_MONITOR').exists() and time.time()-last_restart > 300:
                # The training launcher recovers any interrupted evaluation
                # before resuming the model/optimizer/scheduler state.
                last_restart = time.time()
                try:
                    os.waitpid(supervisor_pid, os.WNOHANG)
                except ChildProcessError:
                    pass
                with (ROOT/'antmaze_recovery.log').open('a') as stream:
                    child = subprocess.Popen(['bash', str(ROOT/'scripts/supervise_antmaze.sh')],
                                             stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                             start_new_session=True, cwd=ROOT)
                supervisor_pid = child.pid
                print(f'Restarted AntMaze supervisor pid={supervisor_pid}', flush=True)
        except Exception as exc:
            print(f'Monitor error: {type(exc).__name__}: {exc}', flush=True)
            if args.once:
                raise
        time.sleep(30)


if __name__ == '__main__':
    main()
