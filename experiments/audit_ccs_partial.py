"""Read-only training-data audit of the interrupted CCS batch; no optimizer steps."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ccs_batch import (ROOT, load_json, load_development, make_splits, build_model,
                           audit_fit, sha, metrics, write_json, torch, np)


def main():
    run = Path(sys.argv[1]).resolve()
    incident = load_json(run / 'INCIDENT.json')
    task = incident['task']
    directory = run / 'fits' / task['task_id']
    rows = [json.loads(s) for s in (directory / 'epochs.jsonl').read_text().splitlines()]
    config = load_json(run / 'config.json')
    diagnostic_config = dict(config, epochs=len(rows))
    result = audit_fit(directory, task, diagnostic_config, make_splits(824)[0][0])
    x, y, _ = load_development(ROOT / 'original/GAR/data/CCS.npz')
    _, vi = make_splits(824)[0]
    model = build_model()
    cp = torch.load(str(directory / 'resume.pt'), map_location='cpu')
    model.load_state_dict(cp['model'])
    model.eval()
    with torch.no_grad():
        pred, _ = model(torch.from_numpy(x[vi]))
    recomputed = metrics(pred.numpy(), y[vi])
    for key in recomputed:
        if not np.isclose(recomputed[key], rows[-1]['validation'][key], rtol=1e-6, atol=1e-7):
            raise ValueError('Last durable validation differs')
    progress = load_json(run / 'progress.json')
    assert sha(directory / 'resume.pt') == progress['resume_sha256']
    assert not list((run / 'fits').glob('*/COMPLETE.json'))
    assert not (run / 'COMPLETE.json').exists()
    assert not (run / 'FIRST_FIT_ACCEPTED.json').exists()
    report = {'status': 'stopped', 'completed_fits': 0, 'interrupted_fits': 1, 'unstarted_fits': 674,
              'durable_epochs': len(rows), 'durable_optimizer_steps': result['optimizer_steps'],
              'attempted_epoch': len(rows) + 1, 'formal_100_epoch_audit_passed': False,
              'partial_integrity_passed': True, 'last_validation_recomputed': recomputed,
              'partial_selection': result['selection'], 'not_final_method_results': True,
              'elapsed_training_seconds': incident['elapsed_seconds'],
              'min_available_bytes': incident['min_available_bytes'], 'peak_rss_bytes': incident['peak_rss_bytes'],
              'test_evaluated': False, 'incident_sha256': sha(run / 'INCIDENT.json'),
              'failure_state_preserved': False,
              'limitation': 'Only epoch13 recovery is durable; epoch14 failed before journal commit; do not infer failed prediction values or claim 100 epochs'}
    write_json(run / 'PARTIAL_AUDIT.json', report)
    write_json(run / 'STATUS.json', {'status': 'stopped', 'authority': 'INCIDENT.json', 'completed_fits': 0,
               'last_durable_epoch': len(rows), 'note': 'progress.json preserves the last successful epoch; its running status is historical'})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
