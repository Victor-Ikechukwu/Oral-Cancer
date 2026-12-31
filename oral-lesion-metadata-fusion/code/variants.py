"""Extra pooling and fusion variants for the batched bag models (post hoc). Importing this module extends models.init and models.forward."""
import torch, torch.nn.functional as F, models as m
H, DEV = m.H, m.DEV; _init = m.init; R = 16; PUB = ('metablock', 'metanet', 'daft', 'pathomic')
def init(kind, dx, dm, k, seeds):                                        # 'metablock_attn' is a diagnostic: the factor on the image features starts at 1 instead of 0
    base = kind.split('_')[0]; W = _init(base if base in ('image', 'meta', 'gated') else 'gated', dx, dm, k, seeds)
    sh = {'metablock': {'t1': (H, dm), 't2': (H, dm)}, 'metanet': {'t1': (H, dm), 't2': (H, H)}, 'daft': {'t1': (12, H + dm), 't2': (2 * H, 12)}, 'pathomic': {'p1': (R, H), 'p2': (R, H), 'g1': (R, 2 * H), 'g2': (R, 2 * H), 't1': (H, (R + 1) ** 2)}}.get(base, {})
    for n, (o, i) in sh.items():
        a, b = [], []
        for s in seeds: g = torch.Generator().manual_seed(int(s) * 100 + 50 + list(sh).index(n)); a.append((torch.rand(o, i, generator=g) * 2 - 1) / i ** .5); b.append((torch.rand(o, generator=g) * 2 - 1) / i ** .5)
        W[n + '.w'] = torch.stack(a).to(DEV).requires_grad_(); W[n + '.b'] = torch.stack(b).to(DEV).requires_grad_()
    if base == 'metablock':                                              # the original normalises both metadata maps (batch norm): unit-norm rows with a learned scale (1) and shift (0)
        for n in ('t1', 't2'): W[n + '.b'] = torch.full_like(W[n + '.b'], float(kind == 'metablock_attn' and n == 't1')).requires_grad_(); W[n + '.g'] = torch.ones_like(W[n + '.b']).requires_grad_()
    return W
def forward(W, kind, X, mask, M, p=0., full=False):
    G, B, V, _ = X.shape; dr = lambda a, q: F.dropout(a, q, p > 0); base, *pool = kind.split('_'); pool = pool[0] if pool else 'attn'
    L = lambda n, a: torch.baddbmm(W[n + '.b'][:, None], a.reshape(G, -1, a.shape[-1]), W[n + '.w'].transpose(1, 2)).reshape(*a.shape[:-1], -1)
    h = dr(F.gelu(L('fi', dr(X, p / 2))), p); hm = dr(F.gelu(L('fm', M)), p); z = a = None; ex = lambda t: t[:, :, None]
    def pl(h):
        if pool == 'mean': return (h * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp(min=1)
        if pool == 'max': return h.masked_fill(~mask[..., None], -1e4).amax(2)
        s = L('w', torch.tanh(L('V', h)) * torch.sigmoid(L('U', h))).squeeze(-1).masked_fill(~mask, -1e4).softmax(2); return (s[..., None] * h).sum(2)
    if base == 'metablock': N = lambda n: torch.baddbmm(W[n + '.b'][:, None], M, (F.normalize(W[n + '.w'], dim=2) * W[n + '.g'][..., None]).transpose(1, 2)); h = torch.sigmoid(torch.tanh(h * ex(N('t1'))) + ex(N('t2')))
    if base == 'metanet': h = h * ex(torch.sigmoid(L('t2', F.relu(L('t1', M)))))
    f = hi = pl(h)
    if base == 'daft': q = L('t2', F.relu(L('t1', torch.cat([hi, M], -1)))); f = pl((1 + ex(q[..., :H])) * h + ex(q[..., H:]))
    elif base == 'pathomic':
        c = torch.cat([hi, hm], -1); one = torch.ones_like(hi[..., :1]); u = torch.cat([torch.sigmoid(L('g1', c)) * F.relu(L('p1', hi)), one], -1); v = torch.cat([torch.sigmoid(L('g2', c)) * F.relu(L('p2', hm)), one], -1); f = dr(F.gelu(L('t1', (u[..., None] * v[..., None, :]).flatten(-2))), p)
    elif base == 'gated': z = torch.sigmoid(L('g', torch.cat([hi, hm], -1))); f = z * hi + (1 - z) * hm
    elif base == 'meta': f = hm
    o = L('out', f); return (o, a, z) if full else o
m.init, m.forward = init, forward
