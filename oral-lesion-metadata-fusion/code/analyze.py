"""Metrics, group bootstrap, DeLong, calibration, within-stratum AUROC. Usage: analyze.py <dir> <tag> [bags.npz]"""
import sys, json, pickle, warnings, numpy as np, pandas as pd; warnings.filterwarnings('ignore')
from scipy.stats import norm, rankdata; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score, average_precision_score
NAMES = {'meta': 'Metadata network', 'meta_lr': 'Metadata logistic', 'meta_gb': 'Metadata boosting', 'image': 'Image only', 'concat': 'Concatenation', 'gated': 'Gated fusion', 'cross': 'Attention fusion', 'late': 'Late fusion'}
FUS = ['concat', 'gated', 'cross', 'late']; lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
def wauc(y, p, w):
    """AUROC with integer weights (bootstrap multiplicities), ties counted half."""
    o = np.argsort(p); p, y, w = p[o], y[o], w[o]; u, ix = np.unique(p, return_inverse=True); a = np.bincount(ix, w * y, len(u)); b = np.bincount(ix, w * (1 - y), len(u)); return (a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum())
def strat_auc(y, p, w, s):
    n = d = 0
    for c in np.unique(s):
        m = s == c; q = (w * y)[m].sum() * (w * (1 - y))[m].sum()
        if q > 0: n += q * wauc(y[m], p[m], w[m]); d += q
    return n / d
def delong(y, a, b):
    P, N = y == 1, y == 0; m, n = P.sum(), N.sum(); V = []
    for p in (a, b): r = rankdata(p); rp, rn = rankdata(p[P]), rankdata(p[N]); V.append(((r[P] - rp) / n, 1 - (r[N] - rn) / m, ((r[P] - rp) / n).mean()))
    s = np.cov(np.stack([V[0][0], V[1][0]])) / m + np.cov(np.stack([V[0][1], V[1][1]])) / n; d = V[0][2] - V[1][2]; se = np.sqrt(max(s[0, 0] + s[1, 1] - 2 * s[0, 1], 1e-12)); return d, 2 * norm.sf(abs(d / se))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); r = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]).clip(max=1); q = np.empty_like(r); q[o] = r; return q
def boots(g, B=2000, seed=0):
    r = np.random.default_rng(seed); u, ix = np.unique(g, return_inverse=True); return [np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(B)]
def ece(y, p, k=10):
    e = np.array_split(np.argsort(p), k); return sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in e) / len(y)
def analyse(r, strata=None, group=None, B=2000):
    y = r['y']; g = r['group'] if group is None else group; W = [w for w in boots(g, B) if (w * y).sum() > 0 and (w * (1 - y)).sum() > 0]; one = np.ones(len(y)); P, C, SS = {}, {}, {}; rows = []
    for k in NAMES:
        p = r['prob'][k][..., 1]; P[k] = p.mean(0); cal = np.zeros_like(p); se, sp = [], []; R = p.shape[0]; hit = np.zeros_like(p)
        for o, (rep, f, tr, te) in enumerate(r['outer']):
            q = r['inner'][k][o][:, 1]; L = LogisticRegression(C=1e4).fit(lo(q)[:, None], y[tr]); cal[rep, te] = L.predict_proba(lo(p[rep, te])[:, None])[:, 1]; hit[rep, te] = p[rep, te] >= np.quantile(q[y[tr] == 1], .1)
        C[k] = cal.mean(0); SS[k] = hit.mean(0)
    A = {k: np.array([wauc(y, P[k], w) for w in W]) for k in P}; SA = {k: np.array([strat_auc(y, P[k], w, strata) for w in W]) for k in P} if strata is not None else None; ci = lambda v: np.nanpercentile(v, [2.5, 97.5]).round(4).tolist()
    for k in P:
        cw = lambda f: ci([f(w) for w in W]); s = SS[k]; L = LogisticRegression(C=1e6).fit(lo(C[k])[:, None], y); reps = [roc_auc_score(y, r['prob'][k][i, :, 1]) for i in range(R)]
        rows.append(dict(model=k, name=NAMES[k], auroc=roc_auc_score(y, P[k]), auroc_ci=ci(A[k]), auroc_repeat_mean=np.mean(reps), auroc_repeat_sd=np.std(reps, ddof=1), auprc=average_precision_score(y, P[k]), auprc_ci=ci([average_precision_score(y, P[k], sample_weight=w) for w in W[:1000]]),
            sens=s[y == 1].mean(), sens_ci=cw(lambda w: (w * s)[y == 1].sum() / w[y == 1].sum()), spec=1 - s[y == 0].mean(), spec_ci=cw(lambda w: 1 - (w * s)[y == 0].sum() / w[y == 0].sum()), brier_raw=((P[k] - y) ** 2).mean(), brier=((C[k] - y) ** 2).mean(), brier_ci=cw(lambda w: (w * (C[k] - y) ** 2).sum() / w.sum()), ece_raw=ece(y, P[k]), ece=ece(y, C[k]), cal_slope=L.coef_[0, 0], cal_intercept=L.intercept_[0],
            **(dict(within=strat_auc(y, P[k], one, strata), within_ci=ci(SA[k])) if SA else {})))
    T = pd.DataFrame(rows).set_index('model'); single = max(['image', 'meta', 'meta_lr', 'meta_gb'], key=lambda k: T.auroc[k]); cmp = []
    for a, b in [(f, single) for f in FUS] + [(f, 'image') for f in FUS if single != 'image'] + [('image', 'meta_lr')]:
        d = A[a] - A[b]; c = dict(a=a, b=b, delta=T.auroc[a] - T.auroc[b], ci=ci(d), p_boot=min(1, 2 * min((d <= 0).mean() + 1 / len(d), (d >= 0).mean() + 1 / len(d))), p_delong=delong(y, P[a], P[b])[1])
        if SA: e = SA[a] - SA[b]; c.update(within_delta=T.within[a] - T.within[b], within_ci=ci(e), within_p=min(1, 2 * min((e <= 0).mean() + 1 / len(e), (e >= 0).mean() + 1 / len(e))))
        cmp.append(c)
    h = holm([c['p_boot'] for c in cmp[:4] if c['a'] != 'gated']); i = 0
    for c in cmp[:4]:
        if c['a'] != 'gated': c['p_holm'] = h[i]; i += 1
    enc = {k: {e: roc_auc_score(y, v.mean(0)[:, 1]) for e, v in r['by_encoder'][k].items()} for k in ['image', 'concat', 'gated', 'cross', 'late']}
    return dict(n=len(y), positives=int(y.sum()), prevalence=float(y.mean()), best_single=single, models=T.reset_index().to_dict('records'), comparisons=cmp, encoders=enc, encoder_chosen={e: r['best'].count(e) for e in sorted(set(r['best']))}), dict(y=y, **{f'p_{k}': P[k] for k in P}, **{f'c_{k}': C[k] for k in C})
def show(J):
    print(J['n'], J['positives'], 'best single', J['best_single'], J['encoder_chosen'])
    for m in J['models']: print(f"{m['name']:20s} AUROC {m['auroc']:.3f} {np.round(m['auroc_ci'],3)} within {m.get('within', np.nan):.3f} {np.round(m.get('within_ci',[]),3)} AP {m['auprc']:.3f} se {m['sens']:.2f} sp {m['spec']:.2f} brier {m['brier']:.3f} ece {m['ece']:.3f} slope {m['cal_slope']:.2f}")
    for c in J['comparisons']: print({a: (np.round(b, 4).tolist() if not isinstance(b, str) else b) for a, b in c.items()})
    print(pd.DataFrame(J['encoders']).round(3).to_string())
if __name__ == '__main__':
    root, tag = sys.argv[1:3]; r = pickle.load(open(f'{root}/results/cv/{tag}.pkl', 'rb')); s = r['strat'] % 2 if tag.startswith('A') else None; J, Q = analyse(r, s, B=int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    if tag.startswith('A'):
        y = r['y']; pt = pd.read_csv(f'{root}/data/processed/smartom/patients.csv', keep_default_na=False); 
        if len(pt) == len(y):
            for nm, v in [('camp', pt.camp.values), ('camera', pt.device.values)]:
                q = np.zeros(len(y))
                for rep, f, tr, te in r['outer']: rate = {c: y[tr][v[tr] == c].mean() for c in set(v[tr])}; q[te] += [rate.get(c, y[tr].mean()) for c in v[te]]
                J['shortcut_' + nm] = dict(auroc=roc_auc_score(y, q), ci=np.percentile([wauc(y, q, w) for w in boots(r['group'], 1000)], [2.5, 97.5]).tolist()); print('shortcut', nm, J['shortcut_' + nm])
    json.dump(J, open(f'{root}/results/metrics_{tag}.json', 'w'), indent=1, default=float); pd.DataFrame(Q).to_csv(f'{root}/results/oof_{tag}.csv', index=False); show(J)
