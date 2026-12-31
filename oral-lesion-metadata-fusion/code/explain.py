"""Post hoc explanations of the gated model on held-out cases (repeat 1). Usage: explain.py <dir> <A|B> [limit]
Grad-CAM and LIME run through the whole pipeline: image -> encoder -> standardise + PCA -> attention pooling -> gated fusion -> logit difference."""
import sys, json, pickle, zipfile, numpy as np, pandas as pd, torch, torch.nn.functional as F, timm; from PIL import Image, ImageDraw; from skimage.segmentation import slic; from sklearn.decomposition import PCA; from sklearn.linear_model import Ridge; from sklearn.metrics import roc_auc_score; from scipy.stats import spearmanr
import models as m; from models import prep_meta, DEV; from extract_features import build
root, tag = sys.argv[1:3]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6; ds = 'smartom' if tag == 'A' else 'ndb'; o_ = f'{root}/data/processed/{ds}'; r0 = pickle.load(open(f'{root}/results/cv/{tag}.pkl', 'rb')); cnn = [e for e in r0['score']['image'] if e in ('convnext', 'effnetv2', 'resnet50', 'densenet121')]; enc = max(cnn, key=r0['best'].count); print('encoder', enc, {e: r0['best'].count(e) for e in cnn}, flush=True)
B = np.load(f'{o_}/bags_{tag}.npz'); y, mask, S, M, X = B['y'], B['mask'], B['S'], B['M'], B['X_' + enc]; nm = [str(a) for a in B['meta_names']]; n = len(y); d = pd.read_csv(f'{o_}/images.csv', keep_default_na=False)
if tag == 'A': pid = [str(p) for p in B['pid']]; rows = [np.where(d.pid.astype(str).values == p)[0] for p in pid]; src = lambda u, v: (rows[u][v], None)
else: L = d.drop_duplicates('lesion_id').lesion_id.tolist(); rows = [np.where(d.lesion_id.values == q)[0] for q in L]; src = lambda u, v: (rows[u][v // 13], v % 13)
def image(u, v):
    i, t = src(u, v); im = Image.open(f'{o_}/img/{d.img[i]}.jpg').convert('RGB'); return im if t in (None, 12) else im.crop((256 * (t % 4), 256 * (t // 4), 256 * (t % 4) + 256, 256 * (t // 4) + 256))
net, tf = build(enc); net = net.eval().to(DEV); rnd = timm.create_model(net.default_cfg['architecture'] + '.' + (net.default_cfg.get('tag') or ''), pretrained=False, num_classes=0).eval().to(DEV); [p.requires_grad_(False) for q in (net, rnd) for p in q.parameters()]
norm = tf.transforms[-1]; mu_, sd_ = torch.as_tensor(norm.mean, device=DEV)[:, None, None], torch.as_tensor(norm.std, device=DEV)[:, None, None]; full = m.forward
class Fold:                                                             # everything fitted on the training part of one fold
    def __init__(s, o, random_head=False):
        r, f, tr, te = r0['outer'][o]; s.tr, s.te = tr, te; v = X[tr][mask[tr]]; s.mu, s.sd = v.mean(0), v.std(0) + 1e-6; p = PCA(64, svd_solver='randomized', random_state=0).fit((v - s.mu) / s.sd); s.P = torch.tensor(p.components_, device=DEV, dtype=torch.float32); s.pm = torch.tensor(p.mean_, device=DEV, dtype=torch.float32); s.k = 3 / np.sqrt(p.explained_variance_[0]); s.mu, s.sd = torch.tensor(s.mu, device=DEV), torch.tensor(s.sd, device=DEV)
        Z = np.zeros((n, mask.shape[1], 64), np.float32); Z[mask] = s.proj(torch.tensor(X[mask], device=DEV)).cpu().numpy(); s.X = torch.tensor(np.concatenate([Z, S * mask[..., None]], 2).astype(np.float32), device=DEV); s.M = torch.tensor(prep_meta(M, tr), device=DEV); s.mk = torch.tensor(mask, device=DEV); ep = int(r0['epoch']['gated'][enc][o]); jobs = [(0, tr, 1000 * o + 30 + q) for q in range(2)]
        s.W0 = m.init('gated', s.X.shape[-1], s.M.shape[-1], 2, [777 + o, 888 + o]); s.res, s.W = m.fit_many('gated', s.X[None], s.M[None], mask, y, 2, jobs, epochs=(ep,), keep=True); s.W = {a: b.detach() for a, b in s.W.items()}; s.W0 = {a: b.detach() for a, b in s.W0.items()}
    def proj(s, f): return (((f - s.mu) / s.sd) - s.pm) @ s.P.T * s.k
    def logit(s, x, mk, M, W=None, full_=False):                         # x (N,V,dx) -> mean logit difference over the two starts
        G = 2; q = m.forward(W or s.W, 'gated', x.expand(G, *x.shape), mk.expand(G, *mk.shape), M.expand(G, *M.shape), full=True); l = (q[0][..., 1] - q[0][..., 0]).mean(0); return (l, q[1].mean(0), q[2].mean(0)) if full_ else l
    def with_view(s, u, v, z): N = len(z); a = s.X[u].expand(N, -1, -1).clone(); a[:, v, :64] = z; return a, s.mk[u].expand(N, -1), s.M[u].expand(N, -1)
def pooled(e, x): h = e.forward_head(e.forward_features(x), pre_logits=True); return h
@torch.no_grad()
def predict(fo, u, v, x, W=None, e=None):                               # x (N,3,H,W) in 0..1
    out = []
    for q in x.split(64):
        with torch.autocast('cuda'): z = (q - mu_) / sd_; f = (pooled(e or net, z) + pooled(e or net, z.flip(-1))).float() / 2
        out.append(fo.logit(*fo.with_view(u, v, fo.proj(f)), W=W))
    return torch.cat(out)
def gradcam(fo, u, v, x, W=None, e=None):
    e = e or net; z = (x[None] - mu_) / sd_; A = e.forward_features(torch.cat([z, z.flip(-1)])).detach().requires_grad_(True); f = e.forward_head(A, pre_logits=True).mean(0, keepdim=True); l = fo.logit(*fo.with_view(u, v, fo.proj(f)), W=W); g, = torch.autograd.grad(l.sum(), A)
    c = F.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True)); c = (c[:1] + c[1:].flip(-1)) / 2; return F.interpolate(c, x.shape[-2:], mode='bilinear', align_corners=False)[0, 0].detach().cpu().numpy()
def peak(g):                                                             # centre of the strongest 7 x 7 cell; the first highest pixel lies on the image edge, because upsampling leaves flat margins
    c = 16 + 32 * np.arange(7); i, j = np.unravel_index(g[np.ix_(c, c)].argmax(), (7, 7)); return c[i], c[j]
def lime(fo, u, v, x, seg, W=None, e=None, seed=0, N=1000):
    rng = np.random.default_rng(seed); K = seg.max() + 1; Z = rng.random((N, K)) < .5; Z[0] = True; sg = torch.tensor(seg, device=DEV); mean = torch.stack([x[:, sg == k].mean(1) for k in range(K)], 1)[:, sg]; zt = torch.tensor(Z, device=DEV); out = []
    for q in zt.split(64): k = q[:, sg][:, None]; out.append(predict(fo, u, v, torch.where(k, x[None], mean[None]), W, e))
    p = torch.cat(out).cpu().numpy(); ds_ = 1 - Z.sum(1) / np.sqrt(np.maximum(Z.sum(1), 1) * K); w = np.sqrt(np.exp(-ds_ ** 2 / .25 ** 2)); b = Ridge(1.).fit(Z.astype(float), p, sample_weight=w); return b.coef_, b.score(Z.astype(float), p, sample_weight=w)
def curves(fo, u, v, x, mp, steps=20):                                   # deletion and insertion: probability while pixels are blurred away / restored in map order
    H, Wd = x.shape[-2:]; bl = F.interpolate(F.avg_pool2d(x[None], 32, 16, 16, count_include_pad=False), (H, Wd), mode='bilinear', align_corners=False)[0]; r = torch.tensor(np.argsort(np.argsort(-mp.ravel(), kind='stable'), kind='stable').reshape(H, Wd), device=DEV); k = [(r < H * Wd * i / steps)[None] for i in range(steps + 1)]
    p = torch.sigmoid(predict(fo, u, v, torch.cat([torch.stack([torch.where(q, bl, x) for q in k]), torch.stack([torch.where(q, x, bl) for q in k])]))).cpu().numpy(); t = lambda a: float(((a[1:] + a[:-1]) / 2).mean()); return t(p[:steps + 1]), t(p[steps + 1:])
def rho(a, b): a, b = np.ravel(a), np.ravel(b); return float(spearmanr(a, b)[0]) if a.std() > 0 and b.std() > 0 else None
def iou(a, b): h = lambda q: np.argsort(np.argsort(-q.ravel(), kind='stable')) < .2 * q.size; a, b = h(a), h(b); return float((a & b).sum() / (a | b).sum())
poly = {}
if tag == 'A':
    z = zipfile.ZipFile(f'{root}/data/raw/smartom/SMART-OM.zip')
    for q in z.namelist():
        if '/04. Lesion annotation/' in q and q.endswith('.json') and '03. OPMD' in q:
            j = json.loads(z.read(q)); j = j.get('_via_img_metadata', j)
            for a in j.values(): poly.setdefault(a['filename'], []).extend([list(zip(g['shape_attributes']['all_points_x'], g['shape_attributes']['all_points_y'])) for g in a['regions']])
    print('images with outlines', len(poly))
def outline(i, size):
    nme = d.source[i].split('/')[-1]
    if nme not in poly or '03. OPMD' not in d.source[i]: return None
    im = Image.open(f'{o_}/img/{d.img[i]}.jpg'); w, h = d.w[i], d.h[i]; w, h = (h, w) if (w > h) != (im.width > im.height) and w != h else (w, h); c = Image.new('L', (w, h)); [ImageDraw.Draw(c).polygon(p, fill=255) for p in poly[nme]]; far = max(max(max(a / w, b / h) for a, b in p) for p in poly[nme]); return np.asarray(c.resize((size, size), Image.BILINEAR)) > 127, far
folds = [Fold(o) for o in range(5)]; where = {u: o for o in range(5) for u in folds[o].te}; pred = np.zeros(n); att = {}; gate = np.zeros(n)
with torch.no_grad():
    for o, fo in enumerate(folds): l, a, g = fo.logit(fo.X[fo.te], fo.mk[fo.te], fo.M[fo.te], full_=True); pred[fo.te] = l.cpu().numpy(); gate[fo.te] = g.mean(-1).cpu().numpy(); att.update({u: q.cpu().numpy() for u, q in zip(fo.te, a)})
print('AUROC repeat 1', roc_auc_score(y, pred), 'saved run, same encoder', roc_auc_score(y, r0['by_encoder']['gated'][enc][0][:, 1]), flush=True)
# metadata importance: Shapley sampling with the image bag as one player, then permutation importance
names = ['Images'] + nm; SV = np.zeros((n, len(names))); rng = np.random.default_rng(0); NS = 400; H_ = lambda fo: None; perm = {}
grp = {'All metadata': nm} if tag == 'B' else {'All metadata': nm, 'Habits': [c for c in nm if any(q in c for q in ('smok', 'chew', 'areca', 'alcohol', 'habit'))], 'Demographics': ['age', 'male'], 'Comorbidity': ['diabetes', 'hypertension']}
if tag == 'B': grp.update({'Habits': ['tobacco', 'alcohol', 'sun', 'habits_missing'], 'Demographics': [c for c in nm if c.startswith('skin') or c in ('age_group', 'male')]})
@torch.no_grad()
def emb(fo, W):                                                          # attention-pooled image vector for every case; independent of metadata in the gated model
    G = 2; Lr = lambda q, a: torch.baddbmm(W[q + '.b'][:, None], a.reshape(G, -1, a.shape[-1]), W[q + '.w'].transpose(1, 2)).reshape(*a.shape[:-1], -1); h = F.gelu(Lr('fi', fo.X.expand(G, *fo.X.shape))); s = Lr('w', torch.tanh(Lr('V', h)) * torch.sigmoid(Lr('U', h))).squeeze(-1).masked_fill(~fo.mk[None], -1e4).softmax(2); return (s[..., None] * h).sum(2)
@torch.no_grad()
def head(W, hi, Mx):                                                     # hi (2,N,H), Mx (N,dm)
    G = 2; Lr = lambda q, a: torch.baddbmm(W[q + '.b'][:, None], a, W[q + '.w'].transpose(1, 2)); hm = F.gelu(Lr('fm', Mx.expand(G, *Mx.shape))); z = torch.sigmoid(Lr('g', torch.cat([hi, hm], -1))); q = Lr('out', z * hi + (1 - z) * hm); return (q[..., 1] - q[..., 0]).mean(0)
P1 = {k: np.zeros((50, n)) for k in nm + list(grp)}; chk = np.zeros(n)
for fo in folds:
    hi = emb(fo, fo.W); chk[fo.te] = head(fo.W, hi[:, fo.te], fo.M[fo.te]).cpu().numpy(); dm = len(nm)
    for u in fo.te:
        b = rng.choice(fo.tr, NS); od = np.argsort(rng.random((NS, dm + 1)), 1); rk = np.argsort(od, 1); st = np.arange(dm + 2)[None, :, None] > rk[:, None, :]; st = torch.tensor(st.reshape(-1, dm + 1), device=DEV); bb = torch.tensor(np.repeat(b, dm + 2), device=DEV); val = head(fo.W, torch.where(st[None, :, :1], hi[:, [u]], hi[:, bb]), torch.where(st[:, 1:], fo.M[u][None], fo.M[bb])).cpu().numpy().reshape(NS, dm + 2); df = np.diff(val, axis=1); q = np.zeros((NS, dm + 1)); np.put_along_axis(q, od, df, 1); SV[u] = q.mean(0)
    for k in P1:
        c = [nm.index(a) for a in grp.get(k, [k])]
        for s in range(50): Mx = fo.M[fo.te].clone(); Mx[:, c] = Mx[torch.tensor(rng.permutation(len(fo.te)), device=DEV)][:, c]; P1[k][s, fo.te] = head(fo.W, hi[:, fo.te], Mx).cpu().numpy()
assert np.allclose(chk, pred, atol=1e-3); base = roc_auc_score(y, pred); perm = {k: dict(drop=float(np.mean([base - roc_auc_score(y, q) for q in v])), sd=float(np.std([base - roc_auc_score(y, q) for q in v]))) for k, v in P1.items()}; print('mean |Shapley|', dict(zip(names, np.abs(SV).mean(0).round(3)))); print('permutation', {k: round(v['drop'], 4) for k, v in perm.items()}, flush=True)
# maps
rng = np.random.default_rng(0); U = (np.r_[np.where(y == 1)[0], np.sort(rng.choice(np.where(y == 0)[0], 64, replace=False))] if tag == 'A' else np.arange(n))[:lim]; sub = set(rng.permutation(U)[:40]); recs, maps = [], {}
size = tf.transforms[0].size; size = size if isinstance(size, int) else size[0]
for c, u in enumerate(U):
    fo = folds[where[u]]; v = int(np.argmax(np.where(mask[u], att[u], -1))); im = image(u, v).resize((size, size), Image.BICUBIC); xn = np.asarray(im, np.float32) / 255; x = torch.tensor(xn, device=DEV).permute(2, 0, 1); seg = slic(xn, n_segments=50, compactness=10, start_label=0); K = seg.max() + 1
    lg = float(predict(fo, u, v, x[None])[0]); g = gradcam(fo, u, v, x); w, r2 = lime(fo, u, v, x, seg); lm = w[seg]; gs = np.array([g[seg == k].mean() for k in range(K)]); yy, xx = np.mgrid[:size, :size]; ce = -((yy - size / 2) ** 2 + (xx - size / 2) ** 2.); rd = [np.asarray(Image.fromarray(rng.random((7, 7)).astype(np.float32)).resize((size, size), Image.BILINEAR)) for _ in range(3)]
    q = dict(unit=int(u), y=int(y[u]), view=v, img=d.img[src(u, v)[0]], tile=src(u, v)[1], region=d.region[src(u, v)[0]] if tag == 'A' else '', logit=lg, bag_logit=float(pred[u]), attention=float(att[u][v]), segments=int(K), lime_r2=float(r2), cam_zero=bool(g.max() <= 0), spearman=rho(gs, w), iou20=iou(g, lm)); 
    for k, mp in (('cam', g), ('lime', lm), ('centre', ce)): q[f'del_{k}'], q[f'ins_{k}'] = curves(fo, u, v, x, mp)
    e = [curves(fo, u, v, x, a) for a in rd]; q['del_random'], q['ins_random'] = np.mean(e, 0).tolist(); q['cam_vs_random_encoder'] = rho(g, gradcam(fo, u, v, x, e=rnd)); q['cam_vs_random_head'] = rho(g, gradcam(fo, u, v, x, W=fo.W0))
    if u in sub: q['lime_vs_random_encoder'] = rho(w, lime(fo, u, v, x, seg, e=rnd)[0]); q['lime_vs_random_head'] = rho(w, lime(fo, u, v, x, seg, W=fo.W0)[0]); q['lime_vs_repeat'] = rho(w, lime(fo, u, v, x, seg, seed=1)[0])
    ol = outline(src(u, v)[0], size) if tag == 'A' else None
    if ol:
        ol, far = ol; q.update(area=float(ol.mean()), far=float(far)); sh = lambda a: float(np.maximum(a, 0)[ol].sum() / max(np.maximum(a, 0).sum(), 1e-9)); q.update(cam_share=sh(g), lime_share=sh(lm), centre_share=float(ol[np.hypot(yy - size / 2, xx - size / 2) < size / 4].mean()), cam_hit=bool(ol[peak(g)]), centre_hit=bool(ol[size // 2, size // 2])); t = seg == w.argmax(); q['lime_hit'] = bool(ol[t].mean() >= .5)
    recs.append(q); maps[u] = dict(rgb=np.asarray(im), cam=g.astype(np.float16), seg=seg.astype(np.int16), w=w, outline=ol)
    if c % 20 == 0: print(c, len(U), {k: (round(a, 3) if isinstance(a, float) else a) for k, a in q.items()}, flush=True)
loc = []
if tag == 'A':                                                           # localisation on every OPMD photograph with a released lesion outline
    yy, xx = np.mgrid[:size, :size]; todo = [(u, v) for u in range(n) for v in range(len(rows[u])) if d.y4.astype(int)[rows[u][v]] == 2 and outline(rows[u][v], size) is not None][:lim if lim < 1000 else None]; print('outlined OPMD photographs', len(todo), flush=True)
    for c, (u, v) in enumerate(todo):
        fo = folds[where[u]]; im = image(u, v).resize((size, size), Image.BICUBIC); xn = np.asarray(im, np.float32) / 255; x = torch.tensor(xn, device=DEV).permute(2, 0, 1); seg = slic(xn, n_segments=50, compactness=10, start_label=0); g = gradcam(fo, u, v, x); w, _ = lime(fo, u, v, x, seg); lm = np.maximum(w, 0)[seg]; ol, far = outline(rows[u][v], size); sh = lambda q: float(np.maximum(q, 0)[ol].sum() / max(np.maximum(q, 0).sum(), 1e-9)); t = seg == w.argmax(); ar = float(ol.mean()); ce = np.exp(-((yy - size / 2) ** 2 + (xx - size / 2) ** 2) / (2 * (size / 4) ** 2))
        loc.append(dict(unit=int(u), view=int(v), img=d.img[rows[u][v]], area=ar, far=float(far), attention=float(att[u][v]), n_views=int(mask[u].sum()), logit=float(pred[u]), cam_share=sh(g), lime_share=sh(lm), centre_share=sh(ce), cam_hit=bool(ol[peak(g)]), lime_hit=float(ol[t].mean()), centre_hit=bool(ol[size // 2, size // 2]))); maps[('loc', u, v)] = dict(rgb=np.asarray(im), cam=g.astype(np.float16), seg=seg.astype(np.int16), w=w, outline=ol)
top_is_opmd = [bool(d.y4.astype(int)[rows[u][int(np.argmax(np.where(mask[u], att[u], -1)))]] == 2) for u in range(n) if y[u] == 1] if tag == 'A' else []
json.dump(dict(encoder=enc, localisation=loc, top_attention_is_opmd=top_is_opmd, auroc=base, n_units=len(U), subset=len(sub), records=recs, shapley=dict(names=names, mean_abs=np.abs(SV).mean(0).tolist()), permutation=perm, permutation_repeats=50, pred=pred.tolist(), gate=gate.tolist()), open(f'{root}/results/explain_{tag}{"_test" if lim < 1000 else ""}.json', 'w'), indent=1); pickle.dump(dict(maps=maps, shap=SV, names=names, M=M, y=y, pred=pred), open(f'{root}/results/cv/explain_{tag}{"_test" if lim < 1000 else ""}.pkl', 'wb')); print('done')
