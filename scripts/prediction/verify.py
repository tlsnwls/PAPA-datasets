"""Refit both predictors from the study inputs and verify the reported metrics."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PS = ROOT / 'data/pressure-service-prediction'
RN = ROOT / 'data/resnet-app-prediction'
sys.path.insert(0, str(HERE / 'resnet'))
import train_resnet_multireplica as tr  # noqa: E402


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def run(script, *args):
    result = subprocess.run([sys.executable, '-B', HERE / script, *args], cwd=ROOT,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)


def pressure(work):
    source = PS / 'training/canonical_samples_with_psi_candidates.csv'
    config = PS / 'metadata/settings.json'
    run('pressure/03_future_psi_baseline_ablation.py', source, '--freeze', config,
        '--out', work / 'validation')
    key = ['model', 'feature_set', 'horizon_s']
    def validation(folder):
        table = pd.read_csv(folder / 'future_psi_validation_metrics.csv')
        return table.set_index(key).sort_index()
    actual, ref = validation(work / 'validation'), validation(PS / 'validation')
    if not actual.index.equals(ref.index):
        raise ValueError('Validation candidates differ')
    close(actual[['rmse','mae','ridge_alpha']], ref[['rmse','mae','ridge_alpha']])
    v = actual.loc[('Ridge','PSI+Throttle',20),'rmse']
    baseline = actual.loc[('Ridge','PSI',20),'rmse']
    print(f'Pressure-service: validation RMSE reduction vs PSI alone = {100*(1-v/baseline):.2f}%')
    run('pressure/00_fit_frozen_ridge_abc.py', source, '--predictor-freeze', config,
        '--out', work / 'fit')
    fit = json.loads((work / 'fit/final_fit_manifest.json').read_text())
    close([fit['fit_population']['windows'],fit['fit_population']['runs'],fit['ridge_alpha']],[1764,12,1])
    # Only the predictor just fitted in the temporary directory is loaded.
    run('pressure/03_eval_heldout_d.py', PS / 'test/canonical_D_20s_with_frozen_psi.csv',
        '--predictor-freeze', config, '--model-artifact', next((work / 'fit').glob('*.joblib')),
        '--out', work / 'test')
    def predictions(folder):
        return pd.read_csv(folder / 'heldout_D_predictions.csv').set_index(['run_name','anchor_s']).sort_index()
    pred = predictions(work / 'test')
    ref = predictions(PS / 'test')
    if len(pred) != 588 or not pred.index.equals(ref.index):
        raise ValueError('Unexpected test windows')
    close(pred, ref)
    print(f'Pressure-service: max |refit - logged| = {np.abs(pred.to_numpy()-ref.to_numpy()).max():.3g}')
    folder = work / 'test'
    m = pd.read_csv(folder / 'heldout_D_pooled_metrics.csv')
    close(m[['n','rmse','mae']], pd.read_csv(PS / 'test/heldout_D_pooled_metrics.csv')[['n','rmse','mae']])
    print(m[['model','n','rmse','mae']].to_string(index=False))
    t = pd.read_csv(folder / 'heldout_D_threshold_metrics.csv')
    row = t[(t.model=='Frozen-Ridge') & (t.threshold_name=='nominal')].iloc[0]
    close([row.lead_opportunity_count,row.lead_opportunity_recall],[2,0])
    print('Pressure-service: 0/2 threshold crossings anticipated.')


def resnet():
    meta = RN / 'metadata'
    archive = json.loads((meta / 'training-report.json').read_text())
    folds = pd.read_csv(meta / 'reconstructed-folds.csv')
    alpha_grid = archive['selection_contract']['alpha_candidates']
    selected = {}
    for entry in archive['candidates']:
        h = entry['horizon_seconds']
        samples = tr.read_samples(RN / f'training/samples-h{h}.csv')
        x, y, g = tr.arrays(samples)
        close([len(x), len(set(g)), len({s.run_id for s in samples})], [entry['samples'],49,119])
        table = folds[folds.horizon_s==h].set_index('workload_group',verify_integrity=True)
        groups, counts = np.unique(g,return_counts=True)
        close(table.loc[groups,'samples'],counts)
        fold = table.loc[g,'fold'].to_numpy()
        if set(fold)!=set(range(5)):
            raise ValueError('Incomplete folds')
        w = tr.hierarchical_weights(samples)
        errors, preds = {}, {}
        for a in alpha_grid:
            p = np.full(len(x),np.nan)
            for b in range(5):
                model = tr.fit_residual_ridge([s for s,j in zip(samples,fold) if j!=b],a)
                p[fold==b] = tr.predict(model,x[fold==b])
            if not np.isfinite(p).all():
                raise ValueError('Incomplete cross-validation')
            val = tr.weighted_regression(y,p,w)
            recorded = next(z['weighted_oof_regression'] for z in entry['alpha_comparison'] if z['alpha']==a)
            close([val['rmse'],val['mae']],[recorded['rmse'],recorded['mae']])
            errors[a] = val['rmse']
            preds[a] = p
        a = min(alpha_grid,key=lambda candidate:(errors[candidate],candidate))
        close(a,entry['selected_alpha'])
        gate = tr.candidate_gate(tr.evaluate(samples,preds[a],0.24,h))
        if gate['passed'] != entry['gate']['passed']:
            raise ValueError('Horizon gate differs')
        if gate['passed']:
            selected[h] = tr.fit_residual_ridge(samples,a)
        print(f'ResNet-app: H={h}s, n={len(y)}, alpha={a:g}, validation RMSE={errors[a]:.10f}')
    h = max(selected)
    close(h,60)
    ref = json.loads((meta / 'resnet-ridge-multireplica-h60.json').read_text())
    for name,value in selected[h].items():
        close(value,ref[name])
    test = RN / 'test/samples-h60.csv'
    samples = tr.read_samples(test)
    x, y, _ = tr.arrays(samples)
    close([len(y),len(set(s.run_id for s in samples))],[680,8])
    p = tr.predict(selected[h],x)
    logged = pd.read_csv(test)['recorded_prediction'].to_numpy()
    print(f'ResNet-app: max |refit - logged| = {np.max(np.abs(p-logged)):.3g}')
    close(p,logged)
    evaluation = tr.evaluate(samples,p,0.24,h)
    target = json.loads((RN/'test/h60-holdout-report.json').read_text())['evaluation']
    for key in ('ridge','persistence'):
        m = evaluation[key]['regression']
        close([m[k] for k in ['n','rmse','mae']], [target[key]['regression'][k] for k in ['n','rmse','mae']])
        print(f"{key}: n={m['n']}, RMSE={m['rmse']:.8f}, MAE={m['mae']:.8f}")
    event = evaluation['ridge']['crossing_events']
    close([event['detected_events'],event['events'],event['lead_seconds']['median']],
          [11,21,target['ridge']['crossing_events']['lead_seconds']['median']])
    print(f"ResNet-app: 11/21 threshold crossings anticipated, median lead {event['lead_seconds']['median']:.3f} s.")


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        pressure(Path(tmp))
        resnet()
    print('PASS: RQ3 validation, refit and test comparisons.')
