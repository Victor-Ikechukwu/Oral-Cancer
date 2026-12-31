"""Verify NDB-UFES, cache resized images, find images of the same tissue in different patients (SIFT + RANSAC)."""
import sys, io, os, zipfile, hashlib, json, numpy as np, pandas as pd, cv2, itertools
from PIL import Image; from concurrent.futures import ThreadPoolExecutor
root = sys.argv[1]; raw = f'{root}/data/raw/ndbufes'; o = f'{root}/data/processed/ndb'; os.makedirs(o + '/img', exist_ok=True); cv2.setNumThreads(1)
h = hashlib.sha256(); f = open(f'{raw}/images.zip', 'rb')
while (b := f.read(1 << 24)): h.update(b)
assert h.hexdigest().startswith('0b070a3be1c46c24'), 'checksum mismatch'; print('images.zip checksum OK')
d = pd.read_csv(f'{raw}/ndb-ufes.csv'); z = zipfile.ZipFile(f'{raw}/images.zip'); names = {n.split('/')[-1]: n for n in z.namelist() if n.lower().endswith('.png')}; print('png in zip', len(names), 'missing', [p for p in d.path if p not in names][:5])
blobs = [z.read(names[p]) for p in d.path]
def one(i):
    im = Image.open(io.BytesIO(blobs[i])).convert('RGB'); w, hh = im.size; s = im.resize((round(w * 768 / hh), 768), Image.LANCZOS); s.save(f'{o}/img/N{i:04d}.jpg', quality=95)
    k, ds = cv2.SIFT_create(1200).detectAndCompute(cv2.cvtColor(np.asarray(s), cv2.COLOR_RGB2GRAY), None); return w, hh, hashlib.md5(blobs[i]).hexdigest(), np.array([a.pt for a in k], np.float32), ds.astype(np.float32)
with ThreadPoolExecutor(5) as ex: r = list(ex.map(one, range(len(d))))
d['img'] = [f'N{i:04d}' for i in range(len(d))]; d['w'] = [a[0] for a in r]; d['h'] = [a[1] for a in r]; d['md5'] = [a[2] for a in r]; print('sizes', d.groupby(['w', 'h']).size().to_dict(), 'exact duplicates', d.md5.duplicated(keep=False).sum())
def pair(t):
    i, j = t; m = cv2.BFMatcher().knnMatch(r[i][4], r[j][4], k=2); g = [a for a, b in m if a.distance < .7 * b.distance]
    if len(g) < 15: return None
    H, k = cv2.findHomography(r[i][3][[a.queryIdx for a in g]], r[j][3][[a.trainIdx for a in g]], cv2.RANSAC, 5); return (i, j, len(g), int(k.sum())) if k is not None and k.sum() >= 12 else None
with ThreadPoolExecutor(6) as ex: hits = [x for x in ex.map(pair, itertools.combinations(range(len(d)), 2)) if x]
q = pd.DataFrame(hits, columns=['i', 'j', 'matches', 'inliers']); q['same_patient'] = d.patient_id.values[q.i] == d.patient_id.values[q.j]; q['same_dx'] = d.TaskIV.values[q.i] == d.TaskIV.values[q.j]; q['p1'] = d.patient_id.values[q.i]; q['p2'] = d.patient_id.values[q.j]; q.to_csv(f'{o}/tissue_matches.csv', index=False)
print('matching pairs', len(q), q.groupby(['same_patient', 'same_dx']).size().to_dict()); print(q[~q.same_patient].to_string())
par = {p: p for p in d.patient_id}
def find(a):
    while par[a] != a: a = par[a]
    return a
for a, b in q[['p1', 'p2']].values: par[find(a)] = find(b)
d['group'] = d.patient_id.map(find); print('patients', d.patient_id.nunique(), 'groups', d.group.nunique()); d.to_csv(f'{o}/images.csv', index=False)
