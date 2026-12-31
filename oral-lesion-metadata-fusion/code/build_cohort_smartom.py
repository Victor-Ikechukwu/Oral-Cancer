"""Resolve patient identity, link allowed metadata, remove duplicates, write the Study A cohort."""
import sys, re, json, numpy as np, pandas as pd
root = sys.argv[1]; o = f'{root}/data/processed/smartom'
d = pd.read_csv(f'{o}/index_raw.csv', dtype={'dhash': str}, keep_default_na=False)
m = pd.read_pickle(f'{o}/meta0.pkl'); c = pd.read_pickle(f'{o}/meta1.pkl')
flow = {'images_released': len(d)}
# metadata key -> row
rows = {}
for i, s in enumerate(m[1].astype(str).str.strip()):
    q = re.fullmatch(r'SMITA_R_(\d+)', s)
    if q: k = f'U{q[1]}'
    else:
        q = re.fullmatch(r'SMITA0*(\d+)(-1)?(_W)?', s); k = f"{q[1]}{q[2] or ''}{'W' if q[3] else ''}"
        if k in rows: k = f'{q[1]}W' if f'{q[1]}W' not in rows else f'{q[1]}W?'   # second row of a repeated id = camp participant
    rows[k] = i
AMBIG = {'11W', '12W', '13W'}   # 11W: two candidate rows; 12W/13W: images and lesion sites do not match one person each
def key(r):
    if r.num < 0: return None
    if not r.prefixed: return f'U{r.num}'
    b = f'{r.num}{r.suffix}'
    if r.camp == 'W':
        if f'{r.num}W' in rows: return f'{r.num}W'
        if r.num == 221: return '221'      # lesion site (lower lip) matches row 221; Ranipet images (dorsal tongue) match 221-1
        if r.num == 5: return '5W'
    return '221-1' if b == '221' and r.camp == 'R' else b
d['pid'] = d.apply(key, axis=1)
flow['excluded_no_patient_id'] = int(d.pid.isna().sum()); flow['excluded_no_patient_id_by_class'] = d[d.pid.isna()].y4.value_counts().to_dict()
d = d[d.pid.notna()]
bad = [p for p in d.pid.unique() if p not in rows or p in AMBIG]
flow['excluded_unlinked_patients'] = bad; flow['excluded_unlinked_images'] = int(d.pid.isin(bad).sum()); d = d[~d.pid.isin(bad)]
# identical files filed under two classes: keep one, more severe label; flag for sensitivity analysis
g = d.groupby('md5').y4; d['conflict'] = g.transform('nunique') > 1
n = len(d); d = d.sort_values(['y4'], ascending=False).drop_duplicates('md5').sort_values('img'); flow['duplicate_files_removed'] = n - len(d); flow['images_with_conflicting_labels'] = int(d.conflict.sum())
# near-identical re-encoded copies of the same patient and region
H = np.array([[int(x) for x in s] for s in d.dhash], np.float32); D = 256 - (H @ H.T + (1 - H) @ (1 - H).T); I, J = np.where(np.triu(D <= 24, 1)); drop = []
for a, b in zip(I, J):
    ra, rb = d.iloc[a], d.iloc[b]; print('near-dup', D[a, b], ra.source[12:], rb.source[12:], ra.pid, rb.pid)
    if ra.pid == rb.pid: lo = a if ra.y4 < rb.y4 else b; hi = b if lo == a else a; drop.append(d.index[lo]); d.loc[d.index[hi], 'conflict'] = ra.y4 != rb.y4 or d.loc[d.index[hi], 'conflict']
d = d.drop(index=set(drop)); flow['near_duplicates_removed'] = len(set(drop))
yes = lambda s: ~s.astype(str).str.strip().isin(['-', '_', '', 'nan'])
num = lambda s: pd.to_numeric(s.astype(str).str.extract(r'(\d+\.?\d*)')[0], errors='coerce')
typ = (m[5].astype(str) + ' ' + m[6].astype(str)).str.lower(); t = pd.DataFrame(index=m.index)
t['age'] = num(m[2]); t['male'] = (m[3].astype(str).str.strip().str.lower() == 'male').astype(int)
for nm, st, kw in [('smoking', 7, 'smok'), ('chewing', 12, 'chew'), ('arecanut', 16, 'areca'), ('alcohol', 20, 'alcoh')]:
    cols = range(st, st + (5 if nm == 'smoking' else 4)); t[nm] = (pd.concat([yes(m[k]) for k in cols], axis=1).any(axis=1) | typ.str.contains(kw)).astype(int)
    dur = 9 if nm == 'smoking' else st + 1; t[nm + '_years'] = num(m[dur]).where(yes(m[dur])).fillna(0)
t['any_habit'] = t[['smoking', 'chewing', 'arecanut', 'alcohol']].max(axis=1)
t['diabetes'] = m[31].astype(str).str.contains('Diabetes').astype(int); t['hypertension'] = m[31].astype(str).str.contains('Hypertension').astype(int)
inv = {v: k for k, v in rows.items()}; t['pid'] = [inv[i] for i in t.index]
t['clin_lesion_present'] = (c[53].astype(str) == 'Present').astype(int); t['clin_classification'] = c[64].astype(str).str.strip(); t['clin_other'] = c[65].astype(str).str.strip()  # audit only, never model inputs
p = d.groupby('pid').agg(n_images=('img', 'size'), n_buccal=('region', lambda s: s.str.contains('buccal').sum()), worst=('y4', 'max'), conflict=('conflict', 'max'), camp=('camp', lambda s: s.iloc[0] or 'R'), device=('device', lambda s: s.mode()[0] or 'none'), nodev=('device', lambda s: (s == '').mean())).reset_index()
p['opmd'] = (p.worst == 2).astype(int); p = p.merge(t, on='pid', how='left')
s = d[~d.conflict].groupby('pid').y4.max(); p['opmd_noconflict'] = (p.pid.map(s) == 2).astype(int)
p.to_csv(f'{o}/patients.csv', index=False); d.drop(columns='dhash').to_csv(f'{o}/images.csv', index=False)
flow.update(images_final=len(d), patients_final=len(p), patients_opmd=int(p.opmd.sum()), image_classes=d.y4.value_counts().sort_index().to_dict())
json.dump(flow, open(f'{root}/results/studyA_cohort_flow.json', 'w'), indent=1, default=int); print(json.dumps(flow, indent=0, default=int))
print(p.isna().sum()[lambda x: x > 0]); print(p.groupby('opmd')[['age', 'male', 'smoking', 'chewing', 'arecanut', 'alcohol', 'diabetes', 'hypertension', 'n_images', 'nodev', 'conflict']].mean().T.round(3))
print(pd.crosstab(p.camp, p.opmd), pd.crosstab(p.device, p.opmd)); print('image label vs clinical sheet\n', pd.crosstab(p.clin_classification, p.worst)); print('habit flag check', pd.crosstab(m[4], t.any_habit))
print(d[d.num.isin([221, 14, 12])][['pid', 'region', 'y4']][lambda x: x.y4 > 0].to_string())
print(d.groupby(d.region.str.contains('buccal')).y4.value_counts().unstack())
