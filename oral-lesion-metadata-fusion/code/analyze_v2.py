"""Metrics for the post hoc extension (ablations, published methods, fine-tuning, explanations). Usage: analyze_v2.py <dir>. Writes results/metrics_v2.json"""
import sys, os, json, pickle, numpy as np; from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix; from analyze import wauc, strat_auc, boots, holm
root = sys.argv[1]; L = lambda f: pickle.load(open(f'{root}/results/cv/{f}.pkl', 'rb')); has = lambda f: os.path.exists(f'{root}/results/cv/{f}.pkl'); J = {}
def boot(g, y): return [w for w in boots(g, 2000) if 0 < (w * y).sum() < w.sum()]
pv = lambda d: float(min(1, 2 * min((d <= 0).mean() + 1 / len(d), (d >= 0).mean() + 1 / len(d)))); ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
class Study:
    def __init__(s, run): s.r = L(run); s.y = s.r['y']; s.W = boot(s.r['group'], s.y); s.c = {}; s.st = s.r['strat'] % 2 if run.startswith('A') else None
    def b(s, p): k = p.tobytes(); s.c[k] = s.c.get(k) if k in s.c else np.array([wauc(s.y, p, w) for w in s.W]); return s.c[k]
    def one(s, p): r = dict(auroc=float(roc_auc_score(s.y, p)), aci=ci(s.b(p))); r.update(dict(within=float(strat_auc(s.y, p, np.ones(len(p)), s.st))) if s.st is not None else {}); return r
    def d(s, p, q):
        e = s.b(p) - s.b(q); r = dict(delta=float(roc_auc_score(s.y, p) - roc_auc_score(s.y, q)), ci=ci(e), p=pv(e))
        if s.st is not None: f = np.array([strat_auc(s.y, p, w, s.st) - strat_auc(s.y, q, w, s.st) for w in s.W]); o = np.ones(len(p)); r.update(within_delta=float(strat_auc(s.y, p, o, s.st) - strat_auc(s.y, q, o, s.st)), within_ci=ci(f), within_p=pv(f))
        return r
ST = {t: Study(t) for t in ('A', 'B', 'B_tier2')}
for t, s in ST.items():
    P = lambda k: s.r['prob'][k][..., 1].mean(0); J[t] = {}
    if has('ablation_' + t):
        A = {k: v['prob'].mean(0) for k, v in L('ablation_' + t).items() if not k.startswith(('superseded', 'diagnostic'))}
        if t != 'B_tier2':
            for k in ('image', 'gated'): A[f'{k}|average of six encoders'] = np.mean([v.mean(0)[:, 1] for v in s.r['by_encoder'][k].values()], 0)
            for k in ('image', 'gated'):
                for e, v in s.r['by_encoder'][k].items(): A[f'{k}|encoder {e}'] = v.mean(0)[:, 1]
        for k, p in A.items(): ref = P(k.split('|')[0]) if not k.startswith('published') else None; J[t][k] = s.one(p) | (dict(ref=float(roc_auc_score(s.y, ref)), **s.d(p, ref)) if ref is not None else dict(vs_image=s.d(p, P('image')), vs_gated=s.d(p, P('gated')))); print(t, k, round(J[t][k]['auroc'], 3), np.round(J[t][k].get('ci'), 3) if 'ref' in J[t][k] else '', flush=True)
        if t != 'B_tier2':
            pk = [k for k in A if k.startswith('published')]
            for w in ('vs_image', 'vs_gated'):
                for k, h in zip(pk, holm([J[t][k][w]['p'] for k in pk])): J[t][k][w]['holm'] = float(h)
    if t != 'B_tier2': J['metablock_runs_' + t] = {k: float(roc_auc_score(s.y, v['prob'].mean(0))) for k, v in L('ablation_' + t).items() if 'metablock' in k}; print(J['metablock_runs_' + t])
    if t == 'B_tier2': J['lesion_only_vs_image'] = s.d(A['gated|only lesion'], P('image')); print('lesion only vs image', J['lesion_only_vs_image'])
    ref = {k: s.one(P(k)) for k in ('image', 'gated', 'concat', 'cross', 'late', 'meta', 'meta_lr')}; [ref[k].update(bacc=float(np.mean([balanced_accuracy_score(s.y, q > .5) for q in s.r['prob'][k][..., 1]])), bacc_avg=float(balanced_accuracy_score(s.y, P(k) > .5))) for k in ref]; J[t]['reference'] = ref
    if has('finetune_' + t):
        F = L('finetune_' + t); ks = ('image', 'concat', 'gated', 'metablock'); R = 0
        while all((k, R, f) in F for k in ks for f in range(5)): R += 1
        if R:
            n = len(s.y); Q = {}
            for k in ks:
                q = np.zeros((R, n)); [q[r].__setitem__(F[k, r, f][0], F[k, r, f][1]) for r in range(R) for f in range(5)]; Q[k] = q.mean(0)
            fz = {k: s.r['by_encoder'][k]['resnet50'][:R].mean(0)[:, 1] for k in ('image', 'concat', 'gated')}; ch = {k: s.r['prob'][k][:R, :, 1].mean(0) for k in ('image', 'gated')}
            J[t]['finetune'] = dict(repeats=R, tuned={k: s.one(q) for k, q in Q.items()}, frozen={k: s.one(q) for k, q in fz.items()}, chosen={k: s.one(q) for k, q in ch.items()}, fusion_vs_image={k: s.d(Q[k], Q['image']) for k in ks[1:]}, tuned_vs_frozen={k: s.d(Q[k], fz[k]) for k in fz}, frozen_fusion_vs_image={k: s.d(fz[k], fz['image']) for k in ('concat', 'gated')}, tuned_vs_chosen={k: s.d(Q[k], ch[k]) for k in ch}); print(t, 'finetune', R, {k: round(v['auroc'], 3) for k, v in J[t]['finetune']['tuned'].items()}, {k: round(v['auroc'], 3) for k, v in J[t]['finetune']['frozen'].items()})
def mean(v, g=None):                                                    # mean with bootstrap interval; g groups several images of one patient
    v = np.array(v, float); ok = ~np.isnan(v); v = v[ok]; g = np.arange(len(v)) if g is None else np.array(g)[ok]; return dict(mean=float(v.mean()), ci=ci([(w * v).sum() / w.sum() for w in boots(g, 2000)]), n=int(len(v)))
for t in 'AB':
    f = f'{root}/results/explain_{t}.json'
    if not os.path.exists(f): continue
    E = json.load(open(f)); R = E['records']; G = lambda k, R=R: [np.nan if q.get(k) is None else float(q[k]) for q in R]; dn = lambda a, b: (np.array(G(a)) - np.array(G(b))); pr = np.array([q['logit'] > 0 for q in R]); yy = np.array([q['y'] for q in R]); gp = None if t == 'A' else ST['B'].r['group'][[q['unit'] for q in R]]
    e = dict(encoder=E['encoder'], auroc=E['auroc'], n=len(R), subset=E['subset'], cam_zero=int(sum(q['cam_zero'] for q in R)), outcomes={k: int(((pr == a) & (yy == b)).sum()) for k, a, b in (('TP', 1, 1), ('FN', 0, 1), ('FP', 1, 0), ('TN', 0, 0))}, shapley=E['shapley'], permutation=E['permutation'])
    for k in ('spearman', 'iou20', 'lime_r2', 'cam_vs_random_encoder', 'cam_vs_random_head', 'lime_vs_random_encoder', 'lime_vs_random_head', 'lime_vs_repeat') + tuple(f'{a}_{b}' for a in ('del', 'ins') for b in ('cam', 'lime', 'centre', 'random')): e[k] = mean(G(k), gp)
    for a in ('del', 'ins'):
        for m1, m2 in (('cam', 'random'), ('lime', 'random'), ('cam', 'centre'), ('lime', 'centre'), ('lime', 'cam')): v = dn(f'{a}_{m1}', f'{a}_{m2}'); b = np.array([(w * v).sum() / w.sum() for w in boots(np.arange(len(v)) if gp is None else gp, 2000)]); e[f'{a}_{m1}-{m2}'] = dict(mean=float(v.mean()), ci=ci(b), p=pv(b))
    if E['localisation']:
        Q = E['localisation']; g = [q['unit'] for q in Q]; import pickle; D = pickle.load(open(f'{root}/results/cv/explain_{t}.pkl', 'rb')); M = D['maps']; c7 = 16 + 32 * np.arange(7)
        cell = lambda m: np.unravel_index(m['cam'].astype(float)[np.ix_(c7, c7)].argmax(), (7, 7)); edge = lambda ij: ij[0] in (0, 6) or ij[1] in (0, 6)   # strongest Grad-CAM cell, and whether it is in the outer ring
        for q in Q: m = M[('loc', q['unit'], q['view'])]; i, j = cell(m); o = m['outline']; q.update(cam_hit_pixel=q['cam_hit'], cam_hit=bool(o[c7[i], c7[j]]), cam_cell=float(o[32 * i:32 * i + 32, 32 * j:32 * j + 32].mean()), cam_ring=edge((i, j)))
        er = {k: [edge(cell(m)) for u, m in M.items() if not isinstance(u, tuple) and D['y'][u] == k] for k in (0, 1)}
        z = {k: [float(q[k]) for q in Q] for k in ('area', 'cam_share', 'lime_share', 'centre_share', 'cam_hit', 'lime_hit', 'centre_hit', 'cam_hit_pixel', 'cam_cell', 'cam_ring')}; e['loc'] = {k: mean(v, g) for k, v in z.items()} | dict(n=len(Q), patients=len(set(g)), max_extent=max(q['far'] for q in Q), median_area=float(np.median(z['area']))); e['loc']['cam-centre'] = mean(np.array(z['cam_share']) - z['centre_share'], g); e['loc']['lime-centre'] = mean(np.array(z['lime_share']) - z['centre_share'], g); e['loc']['cam-area'] = mean(np.array(z['cam_share']) - z['area'], g); e['loc']['lime-area'] = mean(np.array(z['lime_share']) - z['area'], g); e['loc']['hit-area'] = mean(np.array(z['cam_hit']) - z['area'], g); e['loc']['ring_neg'] = mean(er[0]); e['loc']['ring_pos'] = mean(er[1]); T = E['top_attention_is_opmd']; e['top_attention'] = mean(T) | dict(k=int(sum(T)))
    J['explain_' + t] = e; print(t, json.dumps({k: v for k, v in e.items() if k not in ('shapley', 'permutation')}, default=float)[:3500])
json.dump(J, open(f'{root}/results/metrics_v2.json', 'w'), indent=1, default=float)
