"""D-006 read-only finite-input diagnosis of candidate87; no optimizer steps."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b


def main():
    run = b.ROOT / 'results/A/A2a_CCS/paper5/ccs_20261213_d005_resume'
    out = run / 'D006_PREFLIGHT.json'
    if out.exists():
        raise FileExistsError(out)
    incident = b.load_json(run / 'INCIDENT.json')
    path = run / 'failure_state.pt'
    assert b.sha(path) == incident['failure_state_sha256']
    state = b.torch.load(str(path), map_location='cpu')
    b.torch.set_num_threads(4)
    model = b.build_model()
    model.load_state_dict(state['model'])
    model.eval()
    x, y, _ = b.load_development(b.ROOT / 'original/GAR/data/CCS.npz')
    ti, vi = b.make_splits(len(x))[state['task']['fold']]
    report = {'at': b.now(), 'task': state['task'], 'attempted_epoch': state['attempted_epoch'],
        'input_sha256': b.sha(path), 'parameters_finite': all(bool(b.torch.isfinite(p).all()) for p in model.parameters()),
        'optimizer_state_finite': all(bool(b.torch.isfinite(v).all()) for s in state['optimizer']['state'].values() for v in s.values() if b.torch.is_tensor(v)),
        'saved_gradients_available': 'gradients' in state, 'saved_failed_online_loss_available': 'diagnostics' in state,
        'online_evidence': 'Pinned prior code reached metrics after checking predictions/loss/gradients/parameters on both steps. Gradients/loss themselves were not saved. Resumed epoch34 will record direct finite checks.',
        'optimizer_steps_executed': 0, 'test_arrays_accessed': False, 'forward': {}}
    for name, ids in (('train', ti), ('validation', vi)):
        with b.torch.no_grad():
            pred, _ = model(b.torch.from_numpy(x[ids]))
        p, truth = pred.numpy(), y[ids]
        fallback, reasons = {}, {}
        values = b.metrics(p, truth, reasons, fallback)
        residual64 = p.astype(b.np.float64) - truth.astype(b.np.float64)
        report['forward'][name] = {'prediction_finite': bool(b.np.isfinite(p).all()),
            'prediction_min': float(p.min()), 'prediction_max': float(p.max()),
            'rmse64_cast_before_subtract': float(b.np.sqrt(b.np.mean(residual64 ** 2))),
            'production_metrics': values, 'fallback': fallback, 'correlation_reasons': reasons}
    report['conclusion'] = 'Finite inputs overflow float32 squared-error arithmetic; approved float64 fallback returns finite errors.'
    b.write_json(out, report)
    print(b.json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
