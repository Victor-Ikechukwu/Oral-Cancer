"""Study C: shared model over two unpaired cohorts, and missing-modality tests. Usage: study_c.py <dir>
Domain-specific image projections are obtained by placing each cohort's PCA features in its own block of a padded input."""
import sys, json, pickle, os, numpy as np, torch; from sklearn.model_selection import StratifiedGroupKFold; from sklearn.metrics import roc_auc_score
import models as m; from models import prep, DEV; from analyze import wauc, boots
root = sys.argv[1]; A = dict(np.load(f'{root}/data/processed/smartom/bags_A.npz')); B = dict(np.load(f'{root}/data/processed/ndb/bags_B.npz')); ENC = 'biomedclip'; R = 5; NP = 64
an = [str(x) for x in A['meta_names']]; bn = [str(x) for x in B['meta_names']]; ca = lambda n: A['M'][:, an.index(n)]; cb = lambda n: B['M'][:, bn.index(n)]
age = ca('age'); MA = np.c_[np.where(np.isnan(age), np.nan, np.digitize(age, [41, 61])), ca('male'), np.maximum(ca('smoking'), ca('chewing')), ca('alcohol')].astype(np.float32); MB = np.c_[cb('age_group'), cb('male'), cb('tobacco'), cb('alcohol')].astype(np.float32)
nA, nB = len(MA), len(MB); n = nA + nB; V = max(A['mask'].shape[1], B['mask'].shape[1]); y = np.r_[A['y'], B['y']]; dom = np.r_[np.zeros(nA, int), np.ones(nB, int)]; dx = 2 * NP + A['S'].shape[2] + 1
mask = np.zeros((n, V), bool); mask[:nA, :A['mask'].shape[1]] = A['mask']; mask[nA:, :B['mask'].shape[1]] = B['mask']
def build(ta, tb):
    X = np.zeros((n, V, dx), np.float32); Za, ma = prep(A['X_' + ENC], A['mask'], A['S'], MA, ta); Zb, mb = prep(B['X_' + ENC], B['mask'], B['S'], MB, tb); a, b = A['mask'].shape[1], B['mask'].shape[1]
    X[:nA, :a, :NP] = Za[..., :NP]; X[:nA, :a, 2 * NP:-1] = Za[..., NP:]; X[nA:, :b, NP:2 * NP] = Zb[..., :NP]; X[nA:, :b, -1:] = Zb[..., NP:]; return X, np.c_[np.r_[ma, mb], dom * 2. - 1].astype(np.float32)
folds = [[(r, tr, te) for r in range(R) for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=100 + r).split(D['y'], D['strat'], D['group'])] for D in (A, B)]
D = [build(folds[0][i][1], folds[1][i][1]) for i in range(5 * R)]; XD = torch.tensor(np.stack([d[0] for d in D]), device=DEV); MD = torch.tensor(np.stack([d[1] for d in D]), device=DEV); rng = np.random.default_rng(0)
def fit(which, drop):
    """which: joint / A / B. drop: modality dropout, done by adding training copies with one modality blanked."""
    X, M, Y, mk = XD, MD, y, mask
    if drop: X = torch.cat([XD, XD * 0, XD], 1); M0 = MD.clone(); M0[..., :4] = 0; M = torch.cat([MD, MD, M0], 1); Y = np.tile(y, 3); mk = np.tile(mask, (3, 1))
    jobs = []
    for i in range(5 * R):
        a, b = folds[0][i][1], folds[1][i][1] + nA
        b = np.tile(b, round(len(a) / len(b))); t = dict(A=a, B=b, joint=np.r_[a, b])[which]     # repeat the smaller cohort; same exposure per epoch in the joint and separate models
        if drop: t = np.r_[t, t + n, t + 2 * n]
        jobs += [(i, t, 1000 * i + s) for s in range(2)]
    out = [m.fit_many('gated', X, M, mk, Y, 2, jobs[c:c + 10], (80,), keep=True) for c in range(0, len(jobs), 10)]; P = {}
    for cond in ('full', 'no_metadata', 'no_images'):
        P[cond] = np.zeros((R, n)); q = np.zeros((len(jobs), n)); u = torch.arange(n, device=DEV); mt = torch.tensor(mask, device=DEV)
        with torch.no_grad():
            for c, (_, Wt) in enumerate(out):
                di = torch.tensor([j[0] for j in jobs[10 * c:10 * c + 10]], device=DEV); Xc = XD[di] * (cond != 'no_images'); Mc = MD[di].clone(); Mc[..., :4] *= (cond != 'no_metadata')
                q[10 * c:10 * c + 10] = m.forward(Wt, 'gated', Xc, mt.expand(len(di), n, V), Mc).softmax(-1)[..., 1].cpu().numpy()
        q = q.reshape(5 * R, 2, n).mean(1)
        for i in range(5 * R): r = folds[0][i][0]; P[cond][r, folds[0][i][2]] = q[i, folds[0][i][2]]; P[cond][r, folds[1][i][2] + nA] = q[i, folds[1][i][2] + nA]
        P[cond] = P[cond].mean(0)
    return P
J = {}; pred = {}
for drop in (False, True):
    z = '_dropout' if drop else ''; pred['joint' + z] = fit('joint', drop); s = [fit('A', drop), fit('B', drop)]; pred['separate' + z] = {c: np.r_[s[0][c][:nA], s[1][c][nA:]] for c in s[0]}; print('trained, dropout', drop, flush=True)
for nm, ix, g in [('A', slice(0, nA), A['group']), ('B', slice(nA, n), B['group'])]:
    W = [w for w in boots(g, 2000) if 0 < (w * y[ix]).sum() < w.sum()]; J[nm] = {}
    for k in pred:
        for c in pred[k]: J[nm][f'{k}|{c}'] = dict(auroc=roc_auc_score(y[ix], pred[k][c][ix]), ci=np.percentile([wauc(y[ix], pred[k][c][ix], w) for w in W], [2.5, 97.5]).tolist())
    for z in ('', '_dropout'): e = np.array([wauc(y[ix], pred['joint' + z]['full'][ix], w) - wauc(y[ix], pred['separate' + z]['full'][ix], w) for w in W]); J[nm]['joint_minus_separate' + z] = dict(delta=J[nm][f'joint{z}|full']['auroc'] - J[nm][f'separate{z}|full']['auroc'], ci=np.percentile(e, [2.5, 97.5]).tolist(), p=min(1, 2 * min((e <= 0).mean() + 1 / len(e), (e >= 0).mean() + 1 / len(e))))
json.dump(J, open(f'{root}/results/metrics_C.json', 'w'), indent=1, default=float); pickle.dump(pred, open(f'{root}/results/cv/C.pkl', 'wb'))
for a in J:
    for k, v in J[a].items(): print(a, k, {q: np.round(w, 3).tolist() for q, w in v.items()})
