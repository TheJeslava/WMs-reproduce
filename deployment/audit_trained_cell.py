"""Audit a completed full epoch before using its exports for evaluation."""
import argparse
import json
import math
from pathlib import Path

from training_common import ROOT, cells
from reproduce_four_task_direct import atomic_json, now, sha256

import numpy as np
import torch
from omegaconf import OmegaConf
from sampling import epoch_order


def audit(run):
    c = json.loads((run / 'contract.json').read_text())
    if c != cells()[c['id']]:
        raise ValueError('Unexpected training contract')
    complete = json.loads((run / 'COMPLETE.json').read_text())
    budget = json.loads((run / 'budget.json').read_text())
    identities = json.loads((run / 'datasets.json').read_text())
    state = torch.load(run / 'last.ckpt', map_location='cpu', weights_only=False)
    if state['contract'] != c or state['datasets'] != identities:
        raise ValueError('Saved training state has a different contract or datasets')
    lengths = []
    for row in identities:
        path = Path(row['path'])
        if path.stat().st_size != row['size'] or path.stat().st_mtime_ns != row['mtime_ns']:
            raise ValueError(f'Dataset changed: {path}')
        count = row['total_windows']
        indices = torch.randperm(count, generator=torch.Generator().manual_seed(row['split_seed'])).numpy()
        split = math.ceil(count * c['train_fraction'])
        for suffix, expected in [('train', indices[:split]), ('val', indices[split:])]:
            saved = np.load(run / 'splits' / f"{row['task']}_{suffix}.npy")
            if not np.array_equal(saved, expected):
                raise ValueError(f"Training split differs: {row['task']}/{suffix}")
        lengths.append(split)
    order = np.load(run / 'global_order.npy', mmap_mode='r')
    expected_order = epoch_order(lengths, c['sampling'], c['seed'])
    steps = math.ceil(len(expected_order) / c['global_batch'])
    if steps != 22782 or not np.array_equal(order, expected_order):
        raise ValueError('Full-epoch sampling order or budget differs')
    if any(x != steps for x in [state['next_step'], complete['optimizer_steps'], budget['optimizer_steps']]):
        raise ValueError('Training did not finish the complete epoch')
    if state['samples_seen_by_task'].tolist() != [max(lengths)] * 4:
        raise ValueError('Training task coverage differs')
    if not state['optimizer']['state']:
        raise ValueError('No optimizer history')
    effective = json.loads((run / 'effective_model.json').read_text())
    if effective['shared_models'] != 1 or effective['task_specific_parameters']:
        raise ValueError('Expected one shared model')
    if effective['actual_sigreg_weight'] != c['sigreg_weight'] or effective['actual_sadl_weight'] != c['sadl_weight']:
        raise ValueError('Effective regularizer weights differ')
    metrics = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    if metrics[-1]['step'] != steps or metrics[0]['step'] != 1:
        raise ValueError('Missing first/final training metrics')
    first = metrics[0]
    if first['task_windows'] != [64] * 4 or first['regularizer_groups'] != 1 or first['regularizer_min_group_windows'] != 256:
        raise ValueError('Training did not use one full mixed-task statistical population')
    first_batch = json.loads((run / 'first_batch_rank0.json').read_text())[0]
    if first_batch['sample_ids'] != order[:256].tolist() or first_batch['global_positions'] != list(range(256)):
        raise ValueError('First batch differs from global order')
    trained = torch.load(run / 'shared_weights_epoch_1.pt', map_location='cpu', weights_only=True)
    saved_model = {k.removeprefix('models.0.'): v for k, v in state['model'].items() if k.startswith('models.0.')}
    if trained.keys() != saved_model.keys():
        raise ValueError('Exported model keys differ from the completed checkpoint')
    for key, tensor in trained.items():
        if not torch.equal(tensor, saved_model[key]) or not torch.isfinite(tensor).all():
            raise ValueError(f'Exported tensor differs or is nonfinite: {key}')
        if key.endswith('num_batches_tracked') and int(tensor) != steps:
            raise ValueError(f'BatchNorm step count differs: {key}')
    weights = run / 'shared_weights_epoch_1.pt'
    exports = {}
    for task in c['tasks']:
        target = run / 'exports' / task
        if not (target / 'weights_epoch_1.pt').is_symlink():
            raise ValueError('Task exports must link to the shared trained weights')
        if (target / 'weights_epoch_1.pt').resolve() != weights.resolve():
            raise ValueError('Task exports do not share the final model')
        cfg = OmegaConf.load(run / f'{task}_resolved.yaml')
        if cfg.model.encoder.pretrained or cfg.init_weights_path is not None:
            raise ValueError('Training was not configured from scratch')
        if json.loads((target / 'config.json').read_text()) != OmegaConf.to_container(cfg.model, resolve=True):
            raise ValueError('Exported model configuration differs')
        if json.loads((target / 'action_stats.json').read_text()) != json.loads((run / 'action_stats' / f'{task}.json').read_text()):
            raise ValueError('Exported action statistics differ')
        exports[task] = {name: sha256(target / name) for name in
                         ('config.json', 'config.yaml', 'action_stats.json')}
    result = dict(status='PASS', audited_at=now(), cell=c['id'], steps=steps,
                  global_batch=256, accumulation=1, world_size=1,
                  source='from-scratch training, full final epoch; no test-set checkpoint selection',
                  dataset_identity='size and mtime, not full dataset content hash',
                  sampling_order_sha256=sha256(run / 'global_order.npy'),
                  last_checkpoint_sha256=sha256(run / 'last.ckpt'),
                  weights_sha256=sha256(weights), exports=exports)
    atomic_json(run / 'AUDIT.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run.resolve()), indent=2))
