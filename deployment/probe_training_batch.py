"""Test the full statistical batch; never use these diagnostic weights for training."""
import argparse
import json
import os
from pathlib import Path
import random
import time

from training_common import ROOT, cells

os.environ.setdefault('INTACT_HDF5_STRIDED_READ', '1')
os.environ.setdefault('INTACT_SKIP_UNUSED_PATCH_MEAN', '1')
os.environ.setdefault('INTACT_REUSE_ACTION_EMBEDDING', '1')

import numpy as np
import torch
from engine import MixedModel, backward_step
from normalization import STEP_LAYOUT
from protocol import learning_rate
from sampling import GlobalBatches, MixedDataset, collate_mixed, epoch_order
from train_mixed import atomic_json, configure, export_models, save_state, to_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    c = cells()['INTACT_4T_S3072']
    atomic_json(out / 'contract.json', dict(diagnostic_only=True, contract=c,
                changed_from_official=['world_size', 'micro_batch'], optimizer_steps=3))
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(c['deterministic'])
    random.seed(c['seed'])
    np.random.seed(c['seed'])
    torch.manual_seed(c['seed'])
    try:
        cfgs, datasets, identities, models = configure(
            c, json.loads((ROOT / 'datasets.json').read_text()), out, 0)
        model = MixedModel(models, cfgs, c).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'],
                                     weight_decay=c['weight_decay'], fused=True)
        order = epoch_order([len(d) for d in datasets], c['sampling'], c['seed'])
        sampler = GlobalBatches(order, 1, 0, 256, 1)
        dataset = MixedDataset(datasets)
        counts = torch.zeros(4, device='cuda', dtype=torch.long)
        torch.cuda.reset_peak_memory_stats()
        rows = []
        initial = next(model.parameters()).detach().clone()
        for step, indices in enumerate(sampler):
            if step == 3:
                break
            batch = to_device(collate_mixed([dataset[index] for index in indices]),
                              c, torch.device('cuda', 0))
            if len(batch['pixels']) != 256 or torch.bincount(batch['task_id']).tolist() != [64] * 4:
                raise ValueError('Probe batch must contain 64 windows from each task')
            STEP_LAYOUT.update(valid_windows=256, rank_windows=[256], group_windows=[256],
                               regularizer_windows=[256])
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate(c, step, sampler.steps)
            torch.cuda.synchronize()
            started = time.perf_counter()
            metrics = backward_step(model, [batch], step)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), c['grad_clip'])
            if not torch.isfinite(grad).item() or bool(STEP_LAYOUT.pop('nonfinite', False)):
                raise FloatingPointError('Nonfinite loss or gradient')
            optimizer.step()
            counts += metrics['task_counts']
            torch.cuda.synchronize()
            row = dict(step=step + 1, lr=optimizer.param_groups[0]['lr'],
                       seconds=time.perf_counter() - started, grad_norm=float(grad),
                       peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                       metrics={k: float(v) for k, v in metrics.items()
                                if torch.is_tensor(v) and v.numel() == 1})
            rows.append(row)
            atomic_json(out / 'progress.json', row)
            print(json.dumps(row), flush=True)
        change = float((next(model.parameters()).detach() - initial).abs().max())
        if change <= 0:
            raise RuntimeError('Nonzero-learning-rate updates did not change parameters')
        save_state(out, model, optimizer, c, identities, 3, sum(r['seconds'] for r in rows), 0, 1, counts)
        export_models(out, model, cfgs, c)
        state = torch.load(out / 'last.ckpt', map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        atomic_json(out / 'verification.json', dict(status='PASS', diagnostic_only=True,
                    global_batch=256, accumulation=1, optimizer_steps=3,
                    full_epoch_steps=sampler.steps, parameter_max_change=change,
                    checkpoint_reload='strict', execution=model.execution_receipt, steps=rows))
    except Exception as exc:
        atomic_json(out / 'verification.json', dict(status='FAIL', diagnostic_only=True,
                    error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
