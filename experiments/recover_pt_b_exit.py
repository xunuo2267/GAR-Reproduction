"""D-010 manual, two-step review of the interrupted RNC and ConR candidates.

No in-process exception dump survived. Keep the last committed cursor intact,
create a clearly marked post-event report exclusively, then allow only a
hash-verified continuation into a new segment. Never train during review.
"""
import argparse
import json
import math
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import run_pt_b as train
from run_pt_b import b, locate, pb, pt, require
import audit_pt_b as audit


# Fingerprints observed before review. The original r4 program is also archived in r5.
EXITS = {
    4: dict(cursor='d0ce36382aecc5aa31eb7d143f3a211edcc108d63872322e37f124592fe41d59',
            resume='108b369f96d8b0d082619cc3dbf18e8fb676016bd1e56c90e6de56660de85d17',
            log='f59402e6218f2c4676210b0ebb6135b4f887576e630fefad769fbd9d54eb0e62',
            manifest='96a22afa8d848e797b19bdc6e9209f4ba0d529d63479dd2c5c9ae926ed3b52c9',
            bound='2026-12-16T07:14:37+08:00', evidence='subsequent_kernel_start', code=1073807364,
            count=1025, complete=808, epoch=73, task='RNC_lr3_wd1_f1_t2', guard=1468),
    10: dict(cursor='fb2798730169b79a5feb068f09659bea15ca513491d02a02ee58b57ae6b3ea28',
             resume='4bdbfe5c007807c9782abd0dc89305da7eae3912afbaed488fe06c1bec119cde',
             log='2c86038ec1ec1ce27e8394a5d60be86b2a70c85f1e77318d19db4f734c606f92',
             manifest='9fcce422d4a10a8fec35d7a98cf927ebf7d526f61734e3673b9a18f8cb6a7be3',
             bound='2026-12-18T18:31:57.606961+08:00', evidence='confirmed_process_absent', code=None,
             count=1161, complete=936, epoch=51, task='ConR_lr2_wd0_f2_t0', guard=179)}


def review(cfg, x, y, number, ORIGIN, TARGET):
    case = EXITS[number]
    CURSOR, RESUME, LOG, MANIFEST = (case[k] for k in ('cursor','resume','log','manifest'))
    require(not TARGET.exists() and not any((ORIGIN / p).exists() for p in
            ['COMPLETE.json', 'STATUS.json', 'failure_state.pt']), 'Unexpected segment or outcome')
    require(b.sha(ORIGIN / 'progress.json') == CURSOR and b.sha(ORIGIN / 'manifest.json') == MANIFEST
            and b.sha(pb.BASE / ('start_%d.log' % (number+1))) == LOG, 'Source evidence changed')
    pt.verify_inputs(ORIGIN, cfg)
    meta = b.load_json(ORIGIN / 'manifest.json')
    require(meta['source_sha256'] == pb.source_manifest() and b.load_json(ORIGIN / 'config.json') == cfg
            and meta['rank_call_states_sha256'] == b.sha(ORIGIN / 'rank_call_states.pt'), 'Source mismatch')
    tasks, splits = b.tasks(cfg), b.make_splits(4700)
    history = audit.check_lineage(ORIGIN, tasks)
    p = b.load_json(ORIGIN / 'progress.json')
    n = p['processed_fits']
    prior_guard = sum(seg['clock_guard_seconds'] for seg in history)
    require(n == case['count'] and p['epoch'] == case['epoch'] and p['task'] == tasks[n]
            and p['task']['task_id'] == case['task'] and p['resume_sha256'] == RESUME
            and p['status'] == 'running' and len(history) == number, 'Cursor or lineage mismatch')
    owners = pb.origins(ORIGIN)
    timings = [json.loads(s) for s in (ORIGIN / 'timing.jsonl').read_text().splitlines()]
    require(len(timings) == n and timings[-1]['elapsed'] < p['elapsed_seconds'] and
            {d.name for d in (ORIGIN / 'fits').iterdir()} ==
            {t['task_id'] for t in tasks[len(owners):n+1]}, 'Task inventory changed')
    archived, counts = {}, [0, 0]
    for i, t in enumerate(tasks[:n]):
        d = locate(ORIGIN, owners, t['task_id'])
        failed = (d / 'FAILED.json').is_file()
        require(failed != (d / 'COMPLETE.json').is_file(), 'Conflicting results')
        result = (pb.audit_failed if failed else pb.audit_fit)(d, t, cfg, splits[t['fold']][0])
        require(result == b.load_json(d / ('FAILED.json' if failed else 'COMPLETE.json'))
                and timings[i]['processed'] == i + 1 and timings[i]['task_id'] == t['task_id']
                and timings[i]['full'] != failed and timings[i]['epochs'] ==
                (result['valid_epochs'] if failed else cfg['epochs']), 'Prior record mismatch')
        counts[int(failed)] += 1
        archived[t['task_id']] = d.parent.parent.name
    require(counts == [p['completed_fits'], p['failed_fits']] ==
            [case['complete'], n-case['complete']], 'Count mismatch')
    task = tasks[n]
    d = ORIGIN / 'fits' / task['task_id']
    require({s.name for s in d.iterdir()} == {'task.json', 'epochs.jsonl', 'selection.json',
            'predictions.f32', 'initial.pt', 'resume.pt', *['slot_%d.pt' % i for i in range(4)]},
            'Unexpected files in interrupted fit')
    tr, va = splits[task['fold']]
    cp = train.checkpoint(d, task, cfg, tr, p)
    prev = locate(ORIGIN, archived, tasks[n-1]['task_id'])
    previous = audit.read_state(prev / 'resume.pt')['rng']
    model, state = audit.initialize(d, cfg, task, previous, meta['input_sha256'])
    head = {k: v.clone() for k, v in model.state_dict().items() if k.startswith('fc.')}
    rows = [json.loads(s) for s in (d / 'epochs.jsonl').read_text().splitlines()]
    pred = np.fromfile(str(d / 'predictions.f32'), dtype='<f4').reshape(p['epoch'], 940)
    counters = Counter()
    state, selected, retained = audit.inspect_journal(rows, pred, task, tr, va, y, state, counters)
    vx, vy = torch.from_numpy(x[va]).split(256), y[va]
    class Proof:
        def __init__(self):
            self.slots = []

        def writerow(self, row):
            self.slots.append(row)

    proof = Proof()
    actual, diff = audit.check_weights(d, task, retained, selected, model, head, vx, vy, proof)
    audit.check_resume(d, task, rows, state, head, model, vx, vy)
    require(selected == cp['best'] and diff == 0 and len(actual) == 4 and
            b.model_hash(cp['model']) == rows[-1]['retained']['model_sha256'] and
            counters['prediction_rechecks'] == p['epoch'] and
            (counters['rnc_representation_epochs'], counters['rnc_mae_finetuning_epochs']) ==
            ((50, 23) if task['method'] == 'RNC' else (0, 0)), 'Interrupted fit verification failed')
    guard = math.ceil((datetime.fromisoformat(case['bound']) - datetime.fromisoformat(p['updated_at'])).total_seconds())
    require(guard == case['guard'] and p['elapsed_seconds'] + guard < cfg['max_training_seconds'], 'Clock bound')
    report = dict(status='stopped', type='ExternalInterruption', post_event_report=True,
                  message='Process no longer present. No in-process stop record. Root cause undetermined.',
                  session_exit_code=case['code'], last_committed_at=p['updated_at'], exact_exit_time=None,
                  clock_guard_seconds=guard, prior_guard_seconds=prior_guard,
                  elapsed_seconds=p['elapsed_seconds'] + guard, measured_seconds=p['elapsed_seconds']-prior_guard,
                  task=task, epoch=p['epoch'], processed_fits=n, completed_fits=counts[0], failed_fits=counts[1],
                  partial_epoch_unobserved=True, min_available_bytes=timings[-1]['min_available'],
                  peak_rss_bytes=timings[-1]['peak_rss'], sampling_through_fit=n,
                  resume_sha256=RESUME, progress_sha256=CURSOR, manifest_sha256=MANIFEST,
                  console_sha256=LOG, timing_sha256=b.sha(ORIGIN / 'timing.jsonl'),
                  model_sha256=b.model_hash(cp['model']), rng=train.rng_hashes(cp['rng']),
                  checks=dict(counters), weights=proof.slots, next_epoch=p['epoch']+1, automatic_restart=False,
                  review_tool_sha256=b.sha(Path(__file__)), audit_tool_sha256=b.sha(Path(audit.__file__)))
    report[case['evidence']] = case['bound']
    print(b.now(), 'verified', n, 'terminal fits, epoch', p['epoch'], 'predictions',
          counters['prediction_rechecks'], 'slots', len(retained), 'max_diff', diff, flush=True)
    return report, archived, p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--segment', type=int, choices=EXITS, default=4)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--review-only', action='store_true')
    command.add_argument('--incident-sha256')
    args = parser.parse_args()
    cfg = pb.config_frozen()
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(cfg['interop_threads'])
    x, y, info = pt.load_development(cfg)
    ORIGIN = pb.BASE / (pb.RUN.name + '_r%d' % args.segment)
    TARGET = pb.BASE / (pb.RUN.name + '_r%d' % (args.segment+1))
    REPORT = ORIGIN / 'INCIDENT.json'
    reviewed = review(cfg, x, y, args.segment, ORIGIN, TARGET)
    report = reviewed[0]
    if args.review_only:
        with REPORT.open('x', encoding='utf8') as stream:
            json.dump(dict(report, recorded_at=b.now()), stream, indent=2, allow_nan=False)
        print('post_event_incident_sha256', b.sha(REPORT))
        return
    saved = b.load_json(REPORT)
    require(args.incident_sha256 == b.sha(REPORT) and saved.pop('recorded_at') and saved == report,
            'Post-event evidence mismatch')
    meta = pb.prepare(TARGET, cfg, info, pb.gate(cfg), ORIGIN)
    shutil.copyfile(Path(__file__), TARGET / 'exit_review_source.py')
    shutil.copyfile(Path(audit.__file__), TARGET / 'exit_audit_source.py')
    require(b.sha(TARGET / 'exit_audit_source.py') == report['audit_tool_sha256'], 'Audit tool changed')
    meta['exit_review_sha256'] = b.sha(TARGET / 'exit_review_source.py')
    require(meta['exit_review_sha256'] == report['review_tool_sha256'], 'Review tool changed')
    prior, partial = train.import_prefix(ORIGIN, TARGET, meta, reviewed)
    pb.gate(cfg)
    print(b.now(), 'starting', TARGET.name, flush=True)
    train.run_grid(TARGET, cfg, x, y, prior, partial)


if __name__ == '__main__':
    main()
