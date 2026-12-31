"""Tile features and lesion bags for NDB-UFES (tier 1, tier 2, and 3-class label)."""
import sys, os, numpy as np, pandas as pd, torch; from PIL import Image; from extract_features import build, E
root = sys.argv[1]; o = f'{root}/data/processed/ndb'; os.makedirs(o + '/feat', exist_ok=True); d = pd.read_csv(f'{o}/images.csv')
def tiles(i):
    im = Image.open(f'{o}/img/{i}.jpg').convert('RGB'); return [im.crop((x, y, x + 256, y + 256)) for y in range(0, 768, 256) for x in range(0, 1024, 256)] + [im]
T = [t for i in d.img for t in tiles(i)]
for k in E:
    f = f'{o}/feat/{k}.npy'
    if os.path.exists(f): continue
    m, t = build(k); m = m.eval().cuda(); r = []
    with torch.inference_mode(), torch.autocast('cuda'):
        for a in range(0, len(T), 64): x = torch.stack([t(q) for q in T[a:a + 64]]).cuda(); r.append((m(x) + m(x.flip(-1))).float().cpu().numpy() / 2)
    np.save(f, np.concatenate(r)); print(k, np.concatenate(r).shape, flush=True); del m
l = d.drop_duplicates('lesion_id').reset_index(drop=True); b = d.groupby('lesion_id').size().max() * 13; mask = np.zeros((len(l), b), bool); S = np.zeros((len(l), b, 1), np.float32); X = {k: None for k in E}
yn = lambda s: s.map({'Yes': 1., 'Former': 1., 'No': 0.}); t = pd.DataFrame({'age_group': l.age_group, 'male': (l.gender == 'M') * 1.}); t['tobacco'] = yn(l.tobacco_use); t['alcohol'] = yn(l.alcohol_consumption); t['sun'] = yn(l.sun_exposure); t['habits_missing'] = t.tobacco.isna() * 1.
for c in ['White', 'Black', 'Brown']: t['skin_' + c.lower()] = (l.skin_color == c) * 1.
t['skin_missing'] = (l.skin_color == 'Not informed') * 1.; t2 = t.copy()
for c in sorted(l.localization.unique()): t2['site_' + c.lower().replace(' ', '_')] = (l.localization == c) * 1.
t2['size_cm'] = l.larger_size.replace(0, np.nan)
for k in E:
    F = np.load(f'{o}/feat/{k}.npy').reshape(len(d), 13, -1); Z = np.zeros((len(l), b, F.shape[2]), np.float32)
    for i, q in enumerate(l.lesion_id): v = F[d.lesion_id.values == q].reshape(-1, F.shape[2]); Z[i, :len(v)] = v; mask[i, :len(v)] = 1; S[i, :len(v), 0] = np.tile(np.arange(13) == 12, len(v) // 13)
    X['X_' + k] = Z; X.pop(k)
y3 = l.TaskIV.map({'Leukoplakia without dysplasia': 0, 'Leukoplakia with dysplasia': 1, 'OSCC': 2}).values; y = (y3 == 2).astype(int)
for n, yy, M in [('B', y, t), ('B_tier2', y, t2), ('B_3class', y3, t)]:
    np.savez(f'{o}/bags_{n}.npz', y=yy, group=l.group.values, patient=l.patient_id.values, strat=y3, mask=mask, S=S, M=M.values.astype(np.float32), encoders=np.array(list(E)), meta_names=np.array(M.columns.tolist(), dtype='U32'), **X); print(n, mask.shape, np.bincount(yy), M.shape)
l.to_csv(f'{o}/lesions.csv', index=False)
