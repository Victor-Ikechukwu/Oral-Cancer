"""Image-level analyses (random vs patient split; buccal images only) and view-count shortcut test."""
import sys, json, warnings, numpy as np, pandas as pd; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.decomposition import PCA; from sklearn.metrics import roc_auc_score, average_precision_score
from analyze import wauc, boots
root = sys.argv[1]; o = f'{root}/data/processed/smartom'; d = pd.read_csv(f'{o}/images.csv', keep_default_na=False); d['pid'] = d.pid.astype(str); p = pd.read_csv(f'{o}/patients.csv'); p['pid'] = p.pid.astype(str); Z = np.load(f'{o}/bags_A.npz'); MC = [str(c) for c in Z['meta_names']]
X = np.load(f'{o}/feat/biomedclip.npy'); M = p.set_index('pid').loc[d.pid, MC].fillna(p[MC].median()).values; g = pd.factorize(d.pid)[0]; out = {}
def cv(A, y, split, C=.01, R=5):
    P = np.zeros(len(y))
    for r in range(R):
        S = (StratifiedKFold if split == 'image' else StratifiedGroupKFold)(5, shuffle=True, random_state=r)
        for tr, te in S.split(A[0], y, G):
            f = []
            for a, npc in A2(A): t = make_pipeline(StandardScaler(), PCA(npc, random_state=0)) if npc else StandardScaler(); f.append((t.fit_transform(a[tr]) / (npc or 1) ** .5, t.transform(a[te]) / (npc or 1) ** .5))
            P[te] += LogisticRegression(C=1., class_weight='balanced', max_iter=2000).fit(np.hstack([q[0] for q in f]), y[tr]).predict_proba(np.hstack([q[1] for q in f]))[:, 1] / R
    return P
A2 = lambda A: [(a, 64 if a.shape[1] > 100 else 0) for a in A]
def rep(y, P, W): return dict(n=len(y), pos=int(y.sum()), auroc=roc_auc_score(y, P), ci=np.percentile([wauc(y, P, w) for w in W], [2.5, 97.5]).tolist(), auprc=average_precision_score(y, P))
G = g; W = boots(G, 1000); y = (d.y4 == 2).astype(int).values; ab = (d.y4 > 0).astype(int).values
for nm, t in [('opmd', y), ('abnormal', ab)]:
    q = {s: cv([X], t, s) for s in ('image', 'patient')}
    for s in q: out[f'{nm}_{s}_split'] = rep(t, q[s], W)
    e = [wauc(t, q['image'], w) - wauc(t, q['patient'], w) for w in W]; out[f'{nm}_inflation'] = dict(delta=out[f'{nm}_image_split']['auroc'] - out[f'{nm}_patient_split']['auroc'], ci=np.percentile(e, [2.5, 97.5]).tolist())
reg = pd.get_dummies(d.region).values.astype(float); out['opmd_site_only'] = rep(y, cv([reg], y, 'patient'), W)
b = d.region.str.contains('buccal').values; G = g[b]; WB = boots(G, 1000); PB = {n: cv(a, y[b], 'patient') for n, a in dict(image=[X[b]], meta=[M[b]], fusion=[X[b], M[b]]).items()}
for n in PB: out['buccal_' + n] = rep(y[b], PB[n], WB)
e = [wauc(y[b], PB['fusion'], w) - wauc(y[b], PB['image'], w) for w in WB]; out['buccal_fusion_minus_image'] = dict(delta=out['buccal_fusion']['auroc'] - out['buccal_image']['auroc'], ci=np.percentile(e, [2.5, 97.5]).tolist(), p=min(1, 2 * min(np.mean(np.array(e) <= 0) + .001, np.mean(np.array(e) >= 0) + .001)))
V = pd.crosstab(d.pid, d.region).loc[p.pid].values.astype(float); G = np.arange(len(p)); yp = p.opmd.values; WP = boots(G, 1000); out['patient_view_counts_only'] = rep(yp, cv([np.c_[V, V.sum(1)]], yp, 'patient'), WP)
json.dump(out, open(f'{root}/results/image_level_and_shortcuts.json', 'w'), indent=1, default=float)
for k, v in out.items(): print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})
