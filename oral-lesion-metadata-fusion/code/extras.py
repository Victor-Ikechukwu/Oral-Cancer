"""Cohort tables, metadata odds ratios, held-out attention and gate values."""
import sys, json, pickle, warnings, numpy as np, pandas as pd, torch; warnings.filterwarnings('ignore'); from scipy.stats import fisher_exact, mannwhitneyu; import models as m; from models import prep, DEV
root = sys.argv[1]; o = {}
A = dict(np.load(f'{root}/data/processed/smartom/bags_A.npz')); L = dict(np.load(f'{root}/data/processed/ndb/bags_B_tier2.npz'))
def table(M, names, y):
    r = []
    for i, n in enumerate(names):
        v = M[:, i]; a, b = v[(y == 1) & ~np.isnan(v)], v[(y == 0) & ~np.isnan(v)]
        if len(np.unique(v[~np.isnan(v)])) <= 2 and set(np.unique(v[~np.isnan(v)])) <= {0., 1.}:
            t = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]); h = t + .5; lor = np.log(h[0, 0] * h[1, 1] / h[0, 1] / h[1, 0]); se = np.sqrt((1 / h).sum()); r.append(dict(var=str(n), kind='binary', pos=int(a.sum()), npos=len(a), neg=int(b.sum()), nneg=len(b), odds=np.exp(lor), ci=[np.exp(lor - 1.96 * se), np.exp(lor + 1.96 * se)], p=fisher_exact(t)[1]))
        else: r.append(dict(var=str(n), kind='number', pos=[np.mean(a), np.std(a, ddof=1), np.median(a)], npos=len(a), neg=[np.mean(b), np.std(b, ddof=1), np.median(b)], nneg=len(b), p=mannwhitneyu(a, b)[1]))
    return r
o['A'] = table(A['M'], A['meta_names'], A['y']); o['B'] = table(L['M'], L['meta_names'], L['y'])
r = pickle.load(open(f'{root}/results/cv/A.pkl', 'rb')); y, mask = A['y'], A['mask']; n = len(y); out = r['outer']; reg = ['Dorsal tongue', 'Left buccal mucosa', 'Lower arch', 'Lower lip', 'Right buccal mucosa', 'Upper arch', 'Upper lip', 'Ventral tongue']; S = A['S']; att = np.zeros((n, 8)); gate = np.zeros(n)
D = [prep(A['X_' + r['best'][i]], mask, S, A['M'], out[i][2]) for i in range(len(out))]; X = torch.tensor(np.stack([d[0] for d in D]), device=DEV); M = torch.tensor(np.stack([d[1] for d in D]), device=DEV)
_, W = m.fit_many('gated', X, M, mask, y, 2, [(i, out[i][2], 1000 * i + 30) for i in range(len(out))], (80,), keep=True); u = torch.arange(n, device=DEV).expand(len(out), n)
with torch.no_grad(): _, a, z = m.forward(W, 'gated', X, torch.tensor(mask, device=DEV)[u], M, full=True)
a, z = a.cpu().numpy(), z.mean(-1).cpu().numpy(); R = max(q[0] for q in out) + 1
for i, (_, _, _, te) in enumerate(out): att[te] += np.einsum('nv,nvr->nr', a[i][te], S[te]) / R; gate[te] += z[i][te] / R
o['attention'] = {reg[j]: dict(opmd=att[y == 1, j].mean(), other=att[y == 0, j].mean(), opmd_sd=att[y == 1, j].std(ddof=1), other_sd=att[y == 0, j].std(ddof=1)) for j in range(8)}; o['gate_image_weight'] = dict(opmd=gate[y == 1].mean(), other=gate[y == 0].mean())
json.dump(o, open(f'{root}/results/extras.json', 'w'), indent=1, default=float); print(json.dumps(o, default=lambda x: round(float(x), 3))[:6000])
