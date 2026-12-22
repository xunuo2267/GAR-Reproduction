"""D-010 manual review of an instantaneous memory stop between committed epochs.

The poller's minimum and the synchronous pre-epoch probe are separate reads.
Keep both the incident and all recorded resource values unchanged.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch

import run_pt_b as runner
from run_pt_b import b, pt, pb, locate, require, rng_hashes


def review(origin, digest, cfg):
    require(origin.parent == pb.BASE and origin.name.startswith(pb.RUN.name)
            and b.sha(origin / 'INCIDENT.json') == digest, 'Unrecognized incident')
    inc = b.load_json(origin / 'INCIDENT.json')
    require(inc == b.load_json(origin / 'STATUS.json') and inc['status'] == 'stopped'
            and inc['type'] == 'ResourceStop' and inc['message'] == 'Available memory below 2.0 GiB'
            and cfg['stop_available_gib'] == 2 and cfg['startup_available_gib'] == 3
            and inc['min_available_bytes'] >= 2*b.GIB
            and 0 < inc['elapsed_seconds'] < cfg['max_training_seconds']
            and inc['artifacts_bytes'] < cfg['max_artifact_bytes'] - cfg['reserve_mib'] * 2**20,
            'Not an instantaneous stop with remaining budget')
    trace = inc['traceback'].replace(chr(92), '/')
    require('run_pt_b.py", line 262, in run_grid\n    budget.check()' in trace
            and 'src/ccs_batch.py", line 365, in check' in trace
            and trace.endswith('src.ccs_batch.ResourceStop: Available memory below 2.0 GiB\n'),
            'Unexpected stop location')
    pt.verify_inputs(origin, cfg)
    meta = b.load_json(origin / 'manifest.json')
    sources = pb.source_manifest()
    require(sources == meta['source_sha256'] and
            sources['experiments/run_pt_b.py'] == '2d691b347987be60e2d9913105b923e6e376f84f2cd0914c10284b87017ad7a5' and
            sources['src/ccs_batch.py'] == 'cdb6691d037e182091f03763a8335c548d70e6ea90ce11dd09610d6eb7b92a47' and
            meta['rank_call_states_sha256'] == b.sha(origin / 'rank_call_states.pt') and
            b.load_json(origin / 'config.json') == cfg, 'Recovery input drift')
    n = inc['processed_fits']
    matrix, splits = b.tasks(cfg), b.make_splits(4700)
    owners, archived = pb.origins(origin), {}
    timings = [json.loads(s) for s in (origin / 'timing.jsonl').read_text().splitlines()] if n else []
    require(len(timings) == n and inc['task'] == matrix[n], 'Position mismatch')
    counts = [0, 0]
    for i, task in enumerate(matrix[:n]):
        d = locate(origin, owners, task['task_id'])
        failed = (d / 'FAILED.json').is_file()
        require(failed != (d / 'COMPLETE.json').is_file(), 'Conflicting terminal records')
        result = (pb.audit_failed if failed else pb.audit_fit)(d, task, cfg, splits[task['fold']][0])
        require(result == b.load_json(d / ('FAILED.json' if failed else 'COMPLETE.json')) and
                timings[i]['task_id'] == task['task_id'] and timings[i]['processed'] == i+1
                and timings[i]['full'] != failed, 'Archived fit mismatch')
        archived[task['task_id']] = d.parent.parent.name
        counts[int(failed)] += 1
    cursor = b.load_json(origin / 'progress.json')
    task = matrix[n]
    d = origin / 'fits' / task['task_id']
    require(counts == [inc['completed_fits'], inc['failed_fits']] ==
            [cursor['completed_fits'], cursor['failed_fits']] and cursor['processed_fits'] == n
            and cursor['epoch'] + 1 == inc['epoch'] and cursor['elapsed_seconds'] <= inc['elapsed_seconds']
            and not any((d / f).exists() for f in ('FAILED.json', 'COMPLETE.json', 'failure_state.pt'))
            and b.sha(origin / 'failure_state.pt') == inc['failure_state_sha256'], 'Interrupted task mismatch')
    cp = runner.checkpoint(d, task, cfg, splits[task['fold']][0], cursor)
    state = torch.load(str(origin / 'failure_state.pt'), map_location='cpu')
    require(state['task'] == task and state['attempted_epoch'] == inc['epoch']
            and b.model_hash(state['model']) == b.model_hash(cp['model'])
            and state['scheduler'] == cp['scheduler'] and rng_hashes(state['rng']) == rng_hashes(cp['rng'])
            and state['optimizer']['param_groups'] == cp['optimizer']['param_groups']
            and state['optimizer']['state'].keys() == cp['optimizer']['state'].keys()
            and all(torch.equal(s['momentum_buffer'], state['optimizer']['state'][k]['momentum_buffer'])
                    for k, s in cp['optimizer']['state'].items()), 'State mismatch at epoch boundary')
    proof = dict(incident_sha256=digest, origin=origin.name, carried_seconds=inc['elapsed_seconds'],
                 sampled_min_bytes=inc['min_available_bytes'], stop_threshold_bytes=2*b.GIB,
                 instantaneous_bytes=None, trigger='Budget.check synchronous probe before epoch',
                 completed=counts[0], failed=counts[1], cursor=cursor, next_epoch=inc['epoch'],
                 model_sha256=b.model_hash(cp['model']), rng=rng_hashes(cp['rng']),
                 failure_state_sha256=inc['failure_state_sha256'], tool_sha256=b.sha(Path(__file__)),
                 timing_sha256=b.sha(origin / 'timing.jsonl'), owner_count=len(archived),
                 manifest_sha256=b.sha(origin / 'manifest.json'), checks_passed=True)
    print(b.now(), json.dumps(proof), flush=True)
    return (inc, archived, cursor), proof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-from', type=Path, required=True)
    parser.add_argument('--incident-sha256', required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--review-only', action='store_true')
    action.add_argument('--review-sha256')
    args = parser.parse_args()
    cfg = pb.config_frozen()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    x, y, info = pt.load_development(cfg)
    origin = args.resume_from.resolve()
    reviewed, proof = review(origin, args.incident_sha256, cfg)
    evidence = pb.BASE / (origin.name + '_review.json')
    if args.review_only:
        with evidence.open('x', encoding='utf8') as f:
            json.dump(dict(proof, reviewed_at=b.now()), f, indent=2)
        print('review_sha256', b.sha(evidence))
        return
    recorded = b.load_json(evidence)
    require(b.sha(evidence) == args.review_sha256 and recorded.pop('reviewed_at') and recorded == proof,
            'Independent review missing or changed')
    number = 1 if origin == pb.RUN else int(origin.name.split('_r')[-1]) + 1
    run = pb.BASE / (pb.RUN.name + '_r' + str(number))
    require(not run.exists(), 'Refusing duplicate run')
    meta = pb.prepare(run, cfg, info, pb.gate(cfg), origin)
    shutil.copyfile(Path(__file__), run / 'memory_review_source.py')
    require(b.sha(run / 'memory_review_source.py') == proof['tool_sha256'], 'Recovery source changed')
    meta.update(review_sha256=args.review_sha256, review_source_sha256=proof['tool_sha256'])
    prior, partial = runner.import_prefix(origin, run, meta, reviewed)
    pb.gate(cfg)
    print(b.now(), 'starting', run.name, flush=True)
    runner.run_grid(run, cfg, x, y, prior, partial)


if __name__ == '__main__':
    main()
