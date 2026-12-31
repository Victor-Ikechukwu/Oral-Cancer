import sys, numpy as np, pandas as pd
root = sys.argv[1]; o = f'{root}/data/processed/smartom'; d = pd.read_csv(f'{o}/images.csv', keep_default_na=False).reset_index(drop=True); p = pd.read_csv(f'{o}/patients.csv')
MC = ['age', 'male', 'smoking', 'smoking_years', 'chewing', 'chewing_years', 'arecanut', 'arecanut_years', 'alcohol', 'alcohol_years', 'any_habit', 'diabetes', 'hypertension']; REG = sorted(d.region.unique())
def bags(name, p, d, y, S=True):
    ix = [np.where(d.pid.values == q)[0] for q in p.pid]; b = max(map(len, ix)); mask = np.zeros((len(p), b), bool); s = np.zeros((len(p), b, len(REG)), np.float32); r = {}
    for i, k in enumerate(ix): mask[i, :len(k)] = 1; s[i, np.arange(len(k)), [REG.index(d.region[j]) for j in k]] = 1
    E = ['convnext', 'swinv2', 'effnetv2', 'resnet50', 'densenet121', 'biomedclip']
    for e in E:
        F = np.load(f'{o}/feat/{e}.npy'); X = np.zeros((len(p), b, F.shape[1]), np.float32)
        for i, k in enumerate(ix): X[i, :len(k)] = F[k]
        r['X_' + e] = X
    np.savez(f'{o}/bags_{name}.npz', y=y, group=np.arange(len(p)), pid=np.array(p.pid.astype(str).tolist(), dtype='U12'), strat=y * 2 + (p.camp == 'W').values, mask=mask, S=s, M=p[MC].values.astype(np.float32), encoders=np.array(E), meta_names=np.array(MC), **r); print(name, mask.shape, y.sum())
bags('A', p, d, p.opmd.values)
# sensitivity cohorts
def sub(name, dd, keep=None):
    q = p[p.pid.isin(dd.pid)].copy(); q['opmd'] = (q.pid.map(dd.groupby('pid').y4.max()) == 2).astype(int)
    if keep is not None: q = q[keep(q)]
    bags(name, q.reset_index(drop=True), dd_full(dd), q.opmd.values)
def dd_full(dd): z = d.copy(); z.loc[~z.index.isin(dd.index), 'pid'] = '__none__'; return z
if len(sys.argv) > 2:
    p['pid'] = p.pid.astype(str); d['pid'] = d.pid.astype(str); cs = p.clin_classification.astype(str).str.lower(); clin = (cs.str.contains('leuk|eryth|submucous')).astype(int); agree = set(p.pid[clin == p.opmd])
    print('image label agrees with clinical sheet', len(agree), 'of', len(p))
    bad = set(d.pid[d.conflict.astype(str) == 'True']); sub('A_noconflict', d, lambda q: ~q.pid.isin(bad)); sub('A_clinagree', d, lambda q: q.pid.isin(agree)); nod = set(d.pid[d.device == '']); sub('A_exif', d, lambda q: ~q.pid.isin(nod))
