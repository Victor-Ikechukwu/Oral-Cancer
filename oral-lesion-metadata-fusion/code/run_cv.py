"""Nested, patient-grouped, repeated cross-validation. Usage: run_cv.py <dir> <bags.npz> <tag> [repeats]"""
import sys, os, time, pickle, warnings, numpy as np, torch; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from models import *
KINDS = ['image', 'meta', 'concat', 'gated', 'cross']; SEEDS = 2
lg = lambda p: np.log(np.clip(p, 1e-5, 1)); rel = lambda a: lg(a)[:, 1:] - lg(a)[:, :1]
LR = lambda C: LogisticRegression(C=C, class_weight='balanced', max_iter=3000); GB = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=60, learning_rate=.05, class_weight='balanced', random_state=0)
def run(B, R=5, log=print):
    y, grp, strat, mask, S, M = (B[a] for a in ('y', 'group', 'strat', 'mask', 'S', 'M')); ENC = [str(e) for e in B['encoders']]; K = int(y.max()) + 1; n = len(y); t0 = time.time(); XE = {e: B['X_' + e] for e in ENC}
    outer = [(r, f, tr, te) for r in range(R) for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100 + r).split(y, strat, grp))]
    inner = [[(tr[a], tr[b]) for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, strat[tr], grp[tr])] for r, f, tr, te in outer]
    sets = [(o, i, t) for o, (r, f, tr, te) in enumerate(outer) for i, t in enumerate([a for a, _ in inner[o]] + [tr])]   # i = 0..2 inner, 3 = full training fold
    P = {k: {e: np.zeros((R, n, K)) for e in ENC} for k in KINDS}; IN = {k: {e: [None] * len(outer) for e in ENC} for k in KINDS}; SC = {k: {e: np.zeros(len(outer)) for e in ENC} for k in KINDS}; EP = {k: {e: np.zeros(len(outer), int) for e in ENC} for k in KINDS}
    for e in ENC:
        D = Parallel(5, prefer='threads')(delayed(prep)(XE[e], mask, S, M, t) for _, _, t in sets); XD = torch.tensor(np.stack([d[0] for d in D]), device=DEV); MD = torch.tensor(np.stack([d[1] for d in D]), device=DEV); del D
        for k in KINDS:
            if k == 'meta' and e != ENC[0]: P[k][e], IN[k][e], SC[k][e], EP[k][e] = P[k][ENC[0]], IN[k][ENC[0]], SC[k][ENC[0]], EP[k][ENC[0]]; continue
            jobs = [(s, t, 1000 * o + 10 * i + q) for s, (o, i, t) in enumerate(sets) for q in range(SEEDS)]; ch = max(20, int(6e5 / mask.shape[1] / XD.shape[-1])); parts = [fit_many(k, XD, MD, mask, y, K, jobs[c:c + ch]) for c in range(0, len(jobs), ch)]; res = {c: np.concatenate([q[c] for q in parts]) for c in CK}; res = {c: v.reshape(len(sets), SEEDS, n, K).mean(1) for c, v in res.items()}
            for o, (r, f, tr, te) in enumerate(outer):
                oof = {c: np.zeros((n, K)) for c in CK}
                for i, (_, b) in enumerate(inner[o]):
                    for c in CK: oof[c][b] = res[c][o * 4 + i][b]
                s = {c: auc(y[tr], oof[c][tr]) for c in CK}; c = max(s, key=s.get); SC[k][e][o] = s[c]; EP[k][e][o] = c; IN[k][e][o] = oof[c][tr]; P[k][e][r][te] = res[c][o * 4 + 3][te]
        log(e, round(time.time() - t0), 's', flush=True)
    best = [max(ENC, key=lambda e: SC['image'][e][o]) for o in range(len(outer))]; prob = {k: np.zeros((R, n, K)) for k in KINDS + ['late', 'meta_lr', 'meta_gb']}; inn = {k: [None] * len(outer) for k in prob}
    late_enc = {e: np.zeros((R, n, K)) for e in ENC}
    for o, (r, f, tr, te) in enumerate(outer):
        for k in KINDS: prob[k][r][te] = P[k][best[o]][r][te]; inn[k][o] = IN[k][best[o]][o]
        a = np.zeros((n, K)); g = a.copy()
        for u, v in inner[o]: m = prep_meta(M, u); a[v] = LR(.3).fit(m[u], y[u]).predict_proba(m[v]); g[v] = GB().fit(M[u], y[u]).predict_proba(M[v])
        m = prep_meta(M, tr); prob['meta_lr'][r][te] = LR(.3).fit(m[tr], y[tr]).predict_proba(m[te]); prob['meta_gb'][r][te] = GB().fit(M[tr], y[tr]).predict_proba(M[te]); inn['meta_lr'][o] = a[tr]; inn['meta_gb'][o] = g[tr]
        for e in ENC:
            Q = np.hstack([rel(IN['image'][e][o]), rel(a[tr])]); st = LR(1.).fit(Q, y[tr]); late_enc[e][r][te] = st.predict_proba(np.hstack([rel(P['image'][e][r][te]), rel(prob['meta_lr'][r][te])]))
            if e == best[o]: prob['late'][r][te] = late_enc[e][r][te]; inn['late'][o] = st.predict_proba(Q)
    P['late'] = late_enc
    return dict(y=y, group=grp, strat=strat, prob=prob, inner=inn, outer=outer, best=best, by_encoder=P, score=SC, epoch=EP, seconds=time.time() - t0)
if __name__ == '__main__':
    root, npz, tag = sys.argv[1:4]; out = f'{root}/results/cv/{tag}.pkl'; os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): sys.exit(print(tag, 'done already'))
    r = run(dict(np.load(npz)), int(sys.argv[4]) if len(sys.argv) > 4 else 5); pickle.dump(r, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out); print(tag, 'finished', round(r['seconds']), 's', {e: r['best'].count(e) for e in set(r['best'])})
