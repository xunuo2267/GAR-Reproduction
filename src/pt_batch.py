"""D-009 adapter. Only the signed development export is an input to training."""
import json
import os
import shutil
import time

import numpy as np
import psutil
import torch

from src import ccs_batch as b

BASE = b.ROOT / 'results/A/PT-a/paper5'
RUN = BASE / 'pt_20261215_d009'
CONFIG = b.ROOT / 'configs/pt_a.json'
INPUTS = ('config.json', 'tasks.json', 'data_manifest.json', 'split_manifest.json')
FILES = ('x.npy', 'y.npy', 'ids.npy', 'data_manifest.json', 'split_manifest.json', 'preprocessing_manifest.json')
SOURCES = ('src/release_pins.py', 'src/pt_batch.py', 'src/pt_locations.py', 'src/ccs_batch.py', 'src/ccs_rng_failure.py', 'src/ccs_objectives.py',
           'experiments/run_pt_a.py', 'experiments/prepare_pt_a.py', 'configs/pt_a.json',
           'tests/test_pt_data.py', 'tests/test_pt_batch.py', 'tests/verify_pt_rng.py',
           'original/GAR/main.py', 'original/GAR/models.py', 'original/GAR/loss.py', 'original/GAR/utils.py')


def source_manifest():
    return {name: b.sha(b.ROOT / name) for name in SOURCES}


def check_environment(manifest):
    expected = dict(torch='2.0.0+cpu', numpy='1.19.2', scipy='1.5.2', sklearn='0.23.2')
    if not manifest['python'].startswith('3.8.5 ') or any(manifest[k] != v for k, v in expected.items()):
        raise ValueError('Unverified runtime')
    for name, digest in b.load_json(CONFIG)['author_sha256'].items():
        if manifest['source_sha256'][name] != digest:
            raise ValueError('Author implementation changed: ' + name)


def load_development(config):
    directory = BASE / 'development'
    index = directory / 'SHA256.json'
    if b.sha(index) != config['development_sha256']:
        raise ValueError('Development export fingerprint mismatch')
    hashes = b.load_json(index)
    if set(hashes) != set(FILES) or any(b.sha(directory / key) != hashes[key] for key in FILES):
        raise ValueError('Invalid or altered Total development export')
    x, y, ids = [np.load(str(directory / f), allow_pickle=False) for f in FILES[:3]]
    if (x.shape != (4700, 19) or y.shape != (4700, 1) or ids.shape != (4700,)
            or x.dtype != np.float32 or y.dtype != np.float32 or ids.dtype != np.int64
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or b.array_hash(ids) != '0a9b011895b7cd47912bde01314f71ead90b5ff6ef565b74963ba6d910028b3a'):
        raise ValueError('Total data dimensions, dtype, values or row identity changed')
    valid_hashes = [b.array_hash(ids[vi]) for _, vi in b.make_splits(len(x))]
    if valid_hashes != config['validation_ids_sha256']:
        raise ValueError('Original row assignments changed')
    return x, y, dict(x_sha256=b.array_hash(x), y_sha256=b.array_hash(y), x_shape=list(x.shape),
                      y_shape=list(y.shape), row_ids='Development positions in ids.npy order',
                      validation_ids_sha256=valid_hashes, ids_sha256=b.array_hash(ids),
                      preprocessing=config['preprocessing'], limitation=config['comparison_level'],
                      export_sha256=hashes, test_evaluated=False, target='Total UPDRS (column 1)')


def preflight(run, config, resume, resume_from):
    if run != RUN or resume_from or run.exists() != resume:
        raise ValueError('Only the D-009 run is approved. Refusing duplicate or cross-batch execution.')
    if resume and any((run / name).exists() for name in ('INCIDENT.json', 'COMPLETE.json', 'RESTORED.json')):
        raise ValueError('Review stopped or completed run before proceeding')
    used = sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())
    remaining = config['max_artifact_bytes'] - used
    if (remaining < config['reserve_mib'] * 2**20 or
            shutil.disk_usage(BASE).free < remaining + config['volume_floor_gib'] * b.GIB):
        raise b.ResourceStop('Insufficient disk space at startup')
    start = time.monotonic()
    while True:
        available = psutil.virtual_memory().available
        print(b.now(), 'startup_available_bytes', available, 'wait_sec', round(time.monotonic()-start, 1), flush=True)
        if available >= config['startup_available_gib'] * b.GIB:
            return
        time.sleep(10)


def verify_inputs(run, config):
    manifest = b.load_json(run / 'manifest.json')
    check_environment(manifest)
    if (manifest['input_sha256'] != {k: b.sha(run / k) for k in INPUTS}
            or b.tasks(config) != b.load_json(run / 'tasks.json')
            or any(b.sha(run / 'source_snapshot' / k) != v for k, v in manifest['source_sha256'].items())):
        raise ValueError('Run inputs, plan or source snapshot mismatch')


def check_first(run, directory, result, config, x, y, valid):
    """Validate the first full candidate of EACH method without moving any RNG."""
    path = run / ('FIRST_COMPLETE_' + result['task']['method'] + '.json')
    if path.exists():
        return
    if result['epochs'] != config['epochs'] or result['optimizer_steps'] != config['epochs'] * 14:
        raise ValueError('Expected full schedule x 14 steps')
    state = b.get_rng()
    try:
        model = b.build_model(config).eval()
        checks = {}
        with torch.no_grad():
            for metric, slot in result['selection'].items():
                ck = torch.load(str(directory / slot['checkpoint']), map_location='cpu')
                model.load_state_dict(ck['model'])
                pred = np.concatenate([model(torch.from_numpy(x[valid[i:i+256]]))[0].numpy()
                                       for i in range(0, len(valid), 256)])
                values = b.metrics(pred, y[valid])
                if values != ck['validation'] or values[metric] != slot['value']:
                    raise ValueError('First full fit validation mismatch')
                checks[metric] = values[metric]
    finally:
        b.set_rng(state)
    b.write_json(path, dict(result, recomputed=checks, validation_sha256=b.array_hash(valid.astype(np.int64)),
                            bytes_before_marker=sum(p.stat().st_size for p in directory.iterdir())))


def record_timing(run, task, budget, start, completed, failed, epochs, full):
    n = completed + failed
    elapsed = budget.seconds()
    row = dict(task_id=task['task_id'], method=task['method'], processed=n, full=full, epochs=epochs,
               seconds=elapsed-start, elapsed=elapsed, at=b.now(), min_available=budget.min_available,
               peak_rss=budget.peak_rss)
    with (run / 'timing.jsonl').open('a', encoding='utf-8') as out:
        out.write(json.dumps(row, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())
    if n == 15 or n % 75 == 0:
        used = budget.size()
        records = [json.loads(s) for s in (run / 'timing.jsonl').read_text().splitlines()]
        full_times = [r['seconds'] for r in records if r['full']]
        forecast = dict(processed=n, completed=completed, failed=failed, elapsed_seconds=elapsed, bytes=used,
                        seconds_remaining=budget.config['max_training_seconds']-elapsed,
                        bytes_remaining=budget.config['max_artifact_bytes']-used,
                        projected_seconds_at_observed_rate=elapsed*675/n, projected_bytes_at_observed_rate=used*675/n,
                        projected_seconds_if_remaining_full=elapsed+(675-n)*(float(np.mean(full_times)) if full_times else 28),
                        projection_only=True)
        b.write_json(run / ('budget_%03d.json' % n), forecast)
        print(b.now(), 'budget', json.dumps(forecast), flush=True)
