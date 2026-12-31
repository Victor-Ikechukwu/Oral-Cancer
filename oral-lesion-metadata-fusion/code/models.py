"""Many small, independent bag models trained in one batched computation (leading axis G = model)."""
import os, torch, torch.nn.functional as F, numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
DEV = os.environ.get('CV_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'); CK = (40, 80, 120, 160); H = 48
def auc(y, p):
    if p.shape[1] == 2: return roc_auc_score(y, p[:, 1])
    return np.mean([roc_auc_score(y == c, p[:, c]) for c in range(p.shape[1])])
def prep(X, mask, S, M, tr, npc=64):
    """Standardise, PCA and impute using training units only; returns transformed arrays for all units."""
    v = X[tr][mask[tr]]; mu, sd = v.mean(0), v.std(0) + 1e-6; pca = PCA(min(npc, len(v) - 1), svd_solver='randomized', random_state=0).fit((v - mu) / sd)
    n, b, d = X.shape; Z = np.zeros((n, b, npc), np.float32); Z[mask] = np.pad(pca.transform((X[mask] - mu) / sd) / np.sqrt(pca.explained_variance_[0]) * 3, ((0, 0), (0, npc - pca.n_components_)))
    return np.concatenate([Z, S * mask[..., None]], 2).astype(np.float32), prep_meta(M, tr)
def prep_meta(M, tr):
    med = np.nan_to_num(np.nanmedian(M[tr], 0)); f = lambda a: np.where(np.isnan(a), med, a); m = f(M[tr]); mm, ms = m.mean(0), m.std(0); ms[ms < 1e-6] = 1
    return np.clip((f(M) - mm) / ms, -4, 4).astype(np.float32)
def init(kind, dx, dm, k, seeds):
    sh = {'fi': (H, dx), 'fm': (H, dm), 'V': (24, H), 'U': (24, H), 'w': (1, 24), 'q': (24, H), 'g': (H, 2 * H), 'out': (k, 2 * H if kind == 'concat' else H)}; W = {}
    for n, (o, i) in sh.items():
        a, b = [], []
        for s in seeds: g = torch.Generator().manual_seed(int(s) * 100 + len(a) * 0 + list(sh).index(n)); a.append((torch.rand(o, i, generator=g) * 2 - 1) / i ** .5); b.append((torch.rand(o, generator=g) * 2 - 1) / i ** .5)
        W[n + '.w'] = torch.stack(a).to(DEV).requires_grad_(); W[n + '.b'] = torch.stack(b).to(DEV).requires_grad_()
    return W
def forward(W, kind, X, mask, M, p=0., full=False):
    """X (G,B,V,dx), mask (G,B,V), M (G,B,dm)."""
    G, B, V, _ = X.shape; dr = lambda a, q: F.dropout(a, q, p > 0)
    L = lambda n, a: torch.baddbmm(W[n + '.b'][:, None], a.reshape(G, -1, a.shape[-1]), W[n + '.w'].transpose(1, 2)).reshape(*a.shape[:-1], -1)
    hm = dr(F.gelu(L('fm', M)), p); h = dr(F.gelu(L('fi', dr(X, p / 2))), p); a = torch.tanh(L('V', h)) * torch.sigmoid(L('U', h)); z = None
    if kind == 'cross': a = a * torch.tanh(L('q', hm))[:, :, None]
    a = L('w', a).squeeze(-1).masked_fill(~mask, -1e4).softmax(2); hi = (a[..., None] * h).sum(2)
    if kind == 'image': f = hi
    elif kind == 'meta': f = hm
    elif kind == 'concat': f = torch.cat([hi, hm], -1)
    elif kind == 'gated': z = torch.sigmoid(L('g', torch.cat([hi, hm], -1))); f = z * hi + (1 - z) * hm
    else: f = hi + hm
    o = L('out', f); return (o, a, z) if full else o
def fit_many(kind, XD, MD, mask, y, k, jobs, epochs=CK, lr=2e-3, wd=5e-2, bs=64, p=.4, keep=False):
    """jobs: (data index, training units, seed). Returns {epoch: (jobs, units, k) probabilities for every unit}."""
    G = len(jobs); n = len(y); T = lambda a, t=None: torch.as_tensor(a, device=DEV, dtype=t); di = T([j[0] for j in jobs]); W = init(kind, XD.shape[-1], MD.shape[-1], k, [j[2] for j in jobs])
    y_, mk = T(y).long(), T(mask); cw = torch.stack([T(len(t) / (k * np.bincount(y[t], minlength=k).clip(1)), torch.float32) for _, t, _ in jobs]); opt = torch.optim.AdamW(W.values(), lr, weight_decay=wd)
    rng = [np.random.default_rng(10007 * j[2] + len(j[1])) for j in jobs]; steps = int(np.ceil(max(len(j[1]) for j in jobs) / bs)); res = {}; torch.manual_seed(0)
    for e in range(1, max(epochs) + 1):
        ix = T(np.stack([np.resize(r.permutation(j[1]), steps * bs) for r, j in zip(rng, jobs)]))
        for q in ix.split(bs, 1):
            o = forward(W, kind, XD[di[:, None], q], mk[q], MD[di[:, None], q], p); t = y_[q]; w = cw.gather(1, t); lp = o.log_softmax(-1); l = -(.95 * lp.gather(2, t[..., None]).squeeze(-1) + .05 * lp.mean(-1))
            opt.zero_grad(set_to_none=True); ((l * w).sum(1) / w.sum(1)).sum().backward(); opt.step()
        if e in epochs:
            with torch.no_grad(): u = torch.arange(n, device=DEV).expand(G, n); res[e] = forward(W, kind, XD[di], mk[u], MD[di]).softmax(-1).cpu().numpy()
    return (res, W) if keep else res
