"""Verify saved CCS validation selections, without fitting or accessing test arrays."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b


def main():
    run = Path(sys.argv[1]).resolve()
    config = b.load_json(run / 'config.json')
    b.torch.set_num_threads(config['cpu_threads'])
    x, y, _ = b.load_development(b.ROOT / 'original/GAR/data/CCS.npz')
    splits = b.make_splits(len(x))
    trace = None
    if 'reference_run' in config:
        from src.ccs_six_trace import Trace
        trace = Trace(run, config, y)
    checks, failures, partial, nulls, fallbacks, rechecks = [], [], [], {}, {}, 0
    previous_rng, transition_checks = None, 0
    for task in b.tasks(config):
        directory = run / 'fits' / task['task_id']
        if not directory.exists():
            continue
        initial = b.torch.load(str(directory / 'initial.pt'), map_location='cpu')
        expected = b.torch.Generator().manual_seed(config['seed']).get_state() if task['call_start'] else previous_rng
        if expected is not None:
            if not b.torch.equal(initial['rng_before_initialization']['torch'], expected):
                raise ValueError('Next candidate initial RNG differs from prior corrected itinerary')
            transition_checks += 1
        rows = [b.json.loads(line) for line in (directory / 'epochs.jsonl').read_text().splitlines()] if (directory / 'epochs.jsonl').exists() else []
        for row in rows:
            for metric, reason in row.get('validation_metric_reasons', {}).items():
                key = task['method'] + '/' + metric
                nulls[key] = nulls.get(key, 0) + 1
            for field in ('train_metric_fallbacks', 'validation_metric_fallbacks'):
                if row.get(field, {}).get('used'):
                    key = task['method'] + '/' + field
                    fallbacks[key] = fallbacks.get(key, 0) + 1
        is_failure = (directory / 'FAILED.json').exists()
        if not (directory / 'COMPLETE.json').exists() and not is_failure:
            if rows:
                b.audit_fit(directory, task, dict(config, epochs=len(rows)), splits[task['fold']][0])
            partial.append({'task': task, 'durable_epochs': len(rows)})
            continue
        if is_failure:
            record = b.audit_failed(directory, task, config, splits[task['fold']][0])
            checked = {'selection': record['selection']}
            failures.append({'task_id': task['task_id'], 'valid_epochs': record['valid_epochs'], 'reason': record['message']})
            previous_rng = b.torch.load(str(directory / 'rng_after_failure.pt'), map_location='cpu')['torch']
        else:
            checked = b.audit_fit(directory, task, config, splits[task['fold']][0])
            if checked != b.load_json(directory / 'COMPLETE.json'):
                raise ValueError('Saved completion record differs from audit')
            previous_rng = b.torch.load(str(directory / 'resume.pt'), map_location='cpu')['rng']['torch']
        if trace is not None:
            trace.verify(task, directory, initial, rows, record if is_failure else None, splits[task['fold']][0])
        vi = splits[task['fold']][1]
        model = b.build_model()
        model.eval()
        for metric, item in checked['selection'].items():
            cp = b.torch.load(str(directory / item['checkpoint']), map_location='cpu')
            model.load_state_dict(cp['model'])
            with b.torch.no_grad():
                pred, _ = model(b.torch.from_numpy(x[vi]))
            values = b.metrics(pred.numpy(), y[vi])
            if values[metric] is None or not b.np.isclose(values[metric], item['value'], rtol=1e-6, atol=1e-7):
                raise ValueError('Selected validation value does not match saved model')
            rechecks += 1
        if not is_failure:
            checks.append(task['task_id'])
    if trace is None:
        b.summarize(run, config, b.tasks(config), require_complete=False)
    elif partial or len(checks)+len(failures) != len(b.tasks(config)):
        raise ValueError('D-007 full audit requires all terminal records')
    result = dict(completed_fits=len(checks), failed_fits=len(failures), failed_candidates=failures, partial_fits=partial,
                  unstarted_fits=len(b.tasks(config)) - len(checks) - len(failures) - len(partial),
                  complete_epochs=len(checks) * 100, durable_partial_epochs=sum(p['durable_epochs'] for p in partial),
                  valid_epochs_before_failure=sum(f['valid_epochs'] for f in failures),
                  selected_checkpoint_forward_rechecks=rechecks, validation_null_counts=nulls,
                  float64_fallback_counts=fallbacks,
                  candidate_initial_rng_transition_checks=transition_checks,
                  test_arrays_accessed=False, checks_passed=True, scope='Saved completed/partial records only',
                  source_validation_summary_sha256=b.sha(run / 'validation_summary.json'))
    if trace is not None:
        result['independent_rng_trace'] = dict(trace.totals)
    b.write_json(run / 'RUN_AUDIT.json', result)
    print(b.json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
