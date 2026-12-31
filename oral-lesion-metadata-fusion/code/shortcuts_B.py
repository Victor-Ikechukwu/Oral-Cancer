"""Study B shortcut baselines (added after the main Study B result): image count and colour statistics only, same outer folds. Usage: shortcuts_B.py <dir>"""
import sys, json, pickle, numpy as np, pandas as pd, cv2; from joblib import Parallel, delayed; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.metrics import roc_auc_score
from analyze import wauc, boots
root = sys.argv[1]; d = f'{root}/data/processed/ndb'; r = pickle.load(open(f'{root}/results/cv/B.pkl', 'rb')); y = r['y']; im = pd.read_csv(f'{d}/images.csv', keep_default_na=False); B = np.load(f'{d}/bags_B.npz')
ids = pd.read_csv(f'{d}/lesions.csv', keep_default_na=False).lesion_id
im['L'] = im.lesion_id.astype(str); ids = [str(i) for i in ids]; ok = im.drop_duplicates('L').set_index('L').diagnosis.reindex(ids); assert ((ok.values == 'OSCC') == (y == 1)).all(), 'order mismatch'
def col(f):
    a = cv2.imdecode(np.fromfile(f, np.uint8), 1); a = cv2.resize(a, (256, 192), interpolation=cv2.INTER_AREA); h = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float); return np.r_[h.mean(0), h.std(0)]
import glob, os; F = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(f'{d}/img/*')}; C = pd.DataFrame(Parallel(4)(delayed(col)(F[k]) for k in im.img)); C['L'] = im.L.values
X = dict(image_count=im.groupby('L').size().reindex(ids).values[:, None].astype(float), colour=C.groupby('L').mean().reindex(ids).values); W = [w for w in boots(r['group'], 2000) if 0 < (w * y).sum() < w.sum()]; o = {}
pi = r['prob']['image'][..., 1].mean(0)
for k, x in X.items():
    p = np.zeros(len(y))
    for rep, f, tr, te in r['outer']: p[te] += make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced')).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1] / 10
    o[k] = dict(auroc=roc_auc_score(y, p), ci=np.percentile([wauc(y, p, w) for w in W], [2.5, 97.5]).tolist()); e = [wauc(y, pi, w) - wauc(y, p, w) for w in W]; o[k]['image_minus'] = dict(delta=roc_auc_score(y, pi) - o[k]['auroc'], ci=np.percentile(e, [2.5, 97.5]).tolist())
json.dump(o, open(f'{root}/results/shortcuts_B.json', 'w'), indent=1); print(json.dumps(o, indent=1))
