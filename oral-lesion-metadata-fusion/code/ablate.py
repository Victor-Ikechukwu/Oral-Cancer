"""Post hoc ablations and published fusion methods on the folds of a finished run. Usage: ablate.py <dir> <A|B|B_tier2> [only]; resumable per variant."""
import sys, os, time, pickle, numpy as np, torch; from joblib import Parallel, delayed; from sklearn.model_selection import StratifiedGroupKFold
import models as m, variants; from models import prep, prep_meta, auc, CK, DEV
root, tag = sys.argv[1:3]; run = {'A': 'A', 'B': 'B', 'B_tier2': 'B_tier2'}[tag]; ds = 'smartom' if tag == 'A' else 'ndb'
r0 = pickle.load(open(f'{root}/results/cv/{run}.pkl', 'rb')); B = np.load(f'{root}/data/processed/{ds}/bags_{tag}.npz'); y, grp, strat, mask, S, M = (B[k] for k in ('y', 'group', 'strat', 'mask', 'S', 'M')); nm = [str(a) for a in B['meta_names']]
XE = {e: B['X_' + e] for e in set(r0['best'])}; n, K, SEEDS = len(y), 2, 2; outer = r0['outer']; R = max(o[0] for o in outer) + 1; out = f'{root}/results/cv/ablation_{tag}.pkl'; res = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
hab = [c for c in nm if any(s in c for s in ('smok', 'chew', 'areca', 'alcohol', 'habit', 'tobacco', 'sun'))]; les = [c for c in nm if c.startswith('site_') or c == 'size_cm']; com = [c for c in nm if c in ('diabetes', 'hypertension')]; GR = {'demographics': [c for c in nm if c not in hab + les + com], 'habits': hab, 'comorbidity': com, 'lesion': les}; GR = {k: v for k, v in GR.items() if v}; print(GR, flush=True)
J = []                                                                   # name, kind, npc, bag mask, use S, metadata columns
add = lambda name, kind, npc=64, mk=None, s=True, cols=None: J.append((name, kind, npc, mask if mk is None else mk, s, cols))
if tag != 'B_tier2':
    for k in ('image', 'gated'):
        add(k + '|rerun', k); add(k + '|mean pooling', k + '_mean'); add(k + '|max pooling', k + '_max'); [add(f'{k}|PCA {q}', k, q) for q in (16, 32, 128)]
        if tag == 'A': add(k + '|no view indicator', k, s=False)
        else: whole = S[..., 0] > 0; add(k + '|tiles only', k, mk=mask & ~whole); add(k + '|whole field only', k, mk=mask & whole)
    for k in variants.PUB: add('published|' + k, k)
    if 'diagnostic|metablock' in sys.argv[3:]: add('diagnostic|metablock', 'metablock_attn')
else: add('gated|rerun', 'gated')
for g, c in GR.items(): add(f'gated|only {g}', 'gated', cols=c); add(f'gated|without {g}', 'gated', cols=[q for q in nm if q not in c]); add(f'meta|only {g}', 'meta', cols=c)
inner = [[(tr[a], tr[b]) for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=r).split(tr, strat[tr], grp[tr])] for r, f, tr, te in outer]; sets = [(o, t) for o in range(len(outer)) for t in [a for a, _ in inner[o]] + [outer[o][2]]]; cache = (None, None)
for name, kind, npc, mk, s, cols in J:
    if name in res or (len(sys.argv) > 3 and name not in sys.argv[3].split(',')): continue
    t0 = time.time(); key = (npc, id(mk), s)
    if cache[0] != key: cache = (None, None); torch.cuda.empty_cache(); D = Parallel(4, prefer='threads')(delayed(prep)(XE[r0['best'][o]], mk, S * s, M, t, npc) for o, t in sets); cache = (key, torch.tensor(np.stack([d[0] for d in D]), device=DEV)); del D
    XD = cache[1]; ix = [nm.index(c) for c in (cols or nm)]; MD = torch.tensor(np.stack([prep_meta(M[:, ix], t) for _, t in sets]), device=DEV)
    jobs = [(i, t, 1000 * o + 10 * (i % 4) + q) for i, (o, t) in enumerate(sets) for q in range(SEEDS)]; ch = max(20, int(6e5 / mask.shape[1] / XD.shape[-1])); P = [m.fit_many(kind, XD, MD, mk, y, K, jobs[c:c + ch]) for c in range(0, len(jobs), ch)]
    P = {c: np.concatenate([q[c] for q in P]).reshape(len(sets), SEEDS, n, K).mean(1) for c in CK}; prob = np.zeros((R, n)); eps = []
    for o, (r, f, tr, te) in enumerate(outer):
        oof = {c: np.zeros((n, K)) for c in CK}
        for i, (_, b) in enumerate(inner[o]):
            for c in CK: oof[c][b] = P[c][4 * o + i][b]
        sc = {c: auc(y[tr], oof[c][tr]) for c in CK}; c = max(sc, key=sc.get); eps.append(c); prob[r, te] = P[c][4 * o + 3][te, 1]
    res[name] = dict(prob=prob, epochs=eps, kind=kind); pickle.dump(res, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out); print(tag, name, 'AUROC', round(auc(y, np.c_[1 - prob.mean(0), prob.mean(0)]), 4), round(time.time() - t0), 's', flush=True)
