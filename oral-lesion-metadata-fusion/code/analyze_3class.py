"""Three risk levels in NDB-UFES: macro AUROC, balanced accuracy, quadratic kappa, confusion."""
import sys, json, pickle, warnings, numpy as np; warnings.filterwarnings('ignore'); from sklearn.metrics import confusion_matrix; from analyze import wauc, boots, NAMES, FUS, holm
root = sys.argv[1]; r = pickle.load(open(f'{root}/results/cv/B_3class.pkl', 'rb')); y = r['y']; W = [w for w in boots(r['group'], 2000) if min((w * (y == c)).sum() for c in range(3)) > 0]; one = np.ones(len(y)); o = {}; Q = (np.subtract.outer(range(3), range(3)) ** 2) / 4
def met(p, w):
    h = p.argmax(1); C = np.array([[(w * ((y == i) & (h == j))).sum() for j in range(3)] for i in range(3)]); a = [wauc((y == c) * 1, p[:, c], w) for c in range(3)]; E = np.outer(C.sum(1), C.sum(0)) / C.sum(); return [np.mean(a), *a, np.mean(np.diag(C) / C.sum(1)), 1 - (Q * C).sum() / (Q * E).sum()]
B = {}
for k in NAMES:
    p = r['prob'][k].mean(0); v = met(p, one); b = np.array([met(p, w) for w in W]); B[k] = b; c = np.percentile(b, [2.5, 97.5], axis=0).T; o[k] = {n: dict(v=v[i], ci=c[i].tolist()) for i, n in enumerate(['macro_auroc', 'auroc_nodysplasia', 'auroc_dysplasia', 'auroc_oscc', 'balanced_accuracy', 'qwk'])}; o[k]['confusion'] = confusion_matrix(y, p.argmax(1)).tolist()
s = max(['image', 'meta', 'meta_lr', 'meta_gb'], key=lambda k: o[k]['macro_auroc']['v']); cmp = []
for k in FUS: d = B[k][:, 0] - B[s][:, 0]; cmp.append(dict(a=k, b=s, delta=o[k]['macro_auroc']['v'] - o[s]['macro_auroc']['v'], ci=np.percentile(d, [2.5, 97.5]).tolist(), p=min(1, 2 * min((d <= 0).mean() + 1 / len(d), (d >= 0).mean() + 1 / len(d)))))
for c, h in zip(cmp, holm([c['p'] for c in cmp])): c['p_holm'] = h
json.dump(dict(models=o, best_single=s, comparisons=cmp), open(f'{root}/results/metrics_B_3class.json', 'w'), indent=1, default=float)
for k in o: print(k, {a: (round(b['v'], 3), np.round(b['ci'], 3).tolist()) for a, b in o[k].items() if a != 'confusion'}, o[k]['confusion'])
print(s, cmp)
