"""Produce auditable final/partial grid accounting; does not fit or evaluate test data."""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b


def main():
    run = Path(sys.argv[1]).resolve()
    config = b.load_json(run / 'config.json')
    matrix = b.tasks(config)
    summaries, failures, fallback_counts, null_counts = {}, [], Counter(), Counter()
    valid_epochs = rng_only_epochs = 0
    for method in config['methods']:
        summaries[method] = {'completed': 0, 'failed': 0, 'unrun': 0, 'interrupted': 0}
    for task in matrix:
        directory = run / 'fits' / task['task_id']
        if (directory / 'COMPLETE.json').exists():
            summaries[task['method']]['completed'] += 1
        elif (directory / 'FAILED.json').exists():
            summaries[task['method']]['failed'] += 1
            record = b.load_json(directory / 'FAILED.json')
            rng_only_epochs += record['rng_correction']['epochs_advanced']
            failures.append({k: record[k] for k in ('task', 'attempted_epoch', 'valid_epochs', 'message', 'stage')})
        elif directory.exists():
            summaries[task['method']]['interrupted'] += 1
        else:
            summaries[task['method']]['unrun'] += 1
        journal = directory / 'epochs.jsonl'
        if not journal.exists():
            continue
        for line in journal.read_text(encoding='utf-8').splitlines():
            row = b.json.loads(line)
            valid_epochs += 1
            for field in ('train_metric_fallbacks', 'validation_metric_fallbacks'):
                if row.get(field, {}).get('used'):
                    fallback_counts[task['method'] + '/' + field] += 1
            for metric in row.get('validation_metric_reasons', {}):
                null_counts[task['method'] + '/' + metric] += 1
    summary = b.load_json(run / 'validation_summary.json')
    choices = b.load_json(run / 'selection_manifest.json')
    for folds in choices.values():
        for metrics in folds.values():
            for item in metrics.values():
                if 'task' in item:
                    directory = run / 'fits' / item['task']['task_id']
                    item['source_fit_status'] = 'failed' if (directory / 'FAILED.json').exists() else 'completed'
    b.write_json(run / 'selection_manifest_audited.json', choices)
    completed = sum(m['completed'] for m in summaries.values())
    failed = sum(m['failed'] for m in summaries.values())
    unrun = sum(m['unrun'] for m in summaries.values())
    interrupted = sum(m['interrupted'] for m in summaries.values())
    if completed + failed + unrun + interrupted != len(matrix):
        raise ValueError('Plan accounting mismatch')
    if not unrun and not interrupted and valid_epochs + rng_only_epochs != len(matrix) * config['epochs']:
        raise ValueError('Training/RNG itinerary epoch accounting mismatch')
    end = b.load_json(run / ('COMPLETE.json' if (run / 'COMPLETE.json').exists() else 'INCIDENT.json'))
    result = {'recorded_at': b.now(), 'planned': len(matrix), 'completed': completed, 'failed': failed,
        'unrun': unrun, 'interrupted': interrupted, 'by_method': summaries, 'valid_committed_epochs': valid_epochs,
        'valid_committed_optimizer_steps': valid_epochs * 2, 'rng_only_epochs_not_training': rng_only_epochs,
        'elapsed_budget_seconds': end['elapsed_seconds'], 'validation': summary['validation'],
        'float64_fallback_counts': dict(fallback_counts), 'validation_null_counts': dict(null_counts),
        'failed_candidates': failures, 'test_evaluated': False,
        'selection_source_sha256': b.sha(run / 'selection_manifest_audited.json'),
        'scope': 'Validation selection across every audited epoch of completed and numerically failed candidates; no test evaluation'}
    b.write_json(run / 'GRID_REPORT.json', result)
    if not unrun and not interrupted:
        from src.release_pins import freeze
        freeze(run / 'GRID_REPORT.json')
    print(b.json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
