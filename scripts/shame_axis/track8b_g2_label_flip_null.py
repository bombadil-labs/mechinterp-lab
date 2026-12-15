"""G2 follow-up: scenario-level label-flip null for the surface-leakage AUROC (explains below-chance AUROC)."""
import json, sys, numpy as np
sys.path.insert(0, 'scripts/shame_axis')
import track8b_surface_leakage as L
g = json.load(open('research/shame-axis/prompts/track8b_sealed_grid_v1.json'))
out = {}
for split in ('eval_sealed_192', 'train_narrow_96'):
    t, y, grp = L.scenario_rows(g[split], cells=('C01', 'C11'))
    y = np.array(y); grp = np.array(grp)
    obs = L.surface_auroc(t, y, grp, n_repeats=1)['auroc_mean']
    rng = np.random.default_rng(0)
    nulls = []
    for k in range(10):
        flip = {s: rng.integers(0, 2) for s in np.unique(grp)}
        yp = np.array([lab ^ flip[s] for lab, s in zip(y, grp)])
        nulls.append(L.surface_auroc(t, yp, grp, n_repeats=1, seed=100 + k)['auroc_mean'])
    out[split] = {'observed': obs, 'null_mean': float(np.mean(nulls)), 'null_min': float(np.min(nulls)), 'null_max': float(np.max(nulls)), 'nulls': nulls}
    print(split, out[split], flush=True)
json.dump(out, open('research/shame-axis/results/phase8_track8b_preflight/g2_leakage_label_flip_null.json', 'w'), indent=2)
