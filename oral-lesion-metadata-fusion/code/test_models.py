import torch, numpy as np, models as m
n = 60; r = np.random.default_rng(0); X = torch.tensor(r.normal(size=(2, n, 5, 12)), dtype=torch.float32, device=m.DEV); M = torch.tensor(r.normal(size=(2, n, 4)), dtype=torch.float32, device=m.DEV); mask = r.random((n, 5)) > .3; mask[:, 0] = 1; y = r.integers(0, 2, n)
jobs = [(0, np.arange(40), 1), (1, np.arange(10, 55), 2), (0, np.arange(20, 60), 3)]
for kind in ['image', 'meta', 'concat', 'gated', 'cross']:
    A = m.fit_many(kind, X, M, mask, y, 2, jobs, (10,), p=0.)[10]; B = m.fit_many(kind, X, M, mask, y, 2, [jobs[1]], (10,), p=0.)[10]; e = np.abs(A[1] - B[0]).max(); print(kind, 'batched vs alone max diff', e); assert e < 1e-3
X2 = X.clone(); X2[:, ~torch.tensor(mask, device=m.DEV)] = 99.; e = np.abs(m.fit_many('gated', X2, M, mask, y, 2, jobs, (10,), p=0.)[10] - m.fit_many('gated', X, M, mask, y, 2, jobs, (10,), p=0.)[10]).max(); print('padding ignored', e); assert e < 1e-3
Y = y.copy(); Y[55:] = 1 - Y[55:]; e = np.abs(m.fit_many('gated', X, M, mask, Y, 2, jobs[:2], (10,), p=0.)[10] - m.fit_many('gated', X, M, mask, y, 2, jobs[:2], (10,), p=0.)[10]).max(); print('held-out labels unused', e); assert e == 0
