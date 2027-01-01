"""So 3 seed (2026 = ban da khoa, 2027, 2028) cua v8 + P3 trong mien, KTC 95% bootstrap ghep cap theo vong bi (phan tang vong x bo, B = 2000).
Chay tu goc repo: python ket_qua/seed/tinh_3_seed.py"""
import numpy as np, pandas as pd

F = {2026: 'ket_qua/trong_mien/p3_p2_ban_ghi_test.csv.gz', 2027: 'ket_qua/seed/ban_ghi_seed2027.csv.gz', 2028: 'ket_qua/seed/ban_ghi_seed2028.csv.gz'}
SNR, COT = ['clean', '10', '5', '0'], ['cnn', 'p3', 'gop']
f = pd.read_csv('src/pipeline/files_folds.csv', low_memory=False)
f['key'] = f.dataset.str.lower() + '/' + f.file.astype(str).str.replace(r'\.\w+$', '', regex=True)
gc = [c for c in ('bearing_uid', 'group', 'bearing_group', 'bearing') if c in f.columns][0]
mp = dict(zip(f.key, f.dataset + ':' + f[gc].astype(str)))
L = []
for sd, p in F.items():
    d = pd.read_csv(p, dtype={'snr': str}); d['seed'] = sd; L.append(d[d.snr.isin(SNR)])
d = pd.concat(L); d['b'] = d.file.map(mp); assert d.b.notna().all()
for c in COT: d['o_' + c] = (d[c] == d.label_id) * 1.
gs, sds = sorted(d.group.unique()), list(F)
T = {}
for (r, ds), x in d.groupby(['round', 'dataset']):
    bs = sorted(x.b.unique()); A = np.zeros((len(bs), 3, 3, 4, 3)); N = np.zeros((len(bs), 3, 3, 4))
    for (b, s, g, n), y in x.groupby(['b', 'seed', 'group', 'snr']):
        i = bs.index(b), sds.index(s), gs.index(g), SNR.index(n); A[i] = y[['o_' + c for c in COT]].sum(); N[i] = len(y)
    T[r, ds] = A, N
def tinh(rng=None, vong=None):
    R = {}
    for (r, ds), (A, N) in T.items():
        w = np.ones(len(A)) if rng is None else np.bincount(rng.integers(0, len(A), len(A)), minlength=len(A))
        R.setdefault(r, []).append(np.einsum('b,bzgsk->zgsk', w, A) / np.einsum('b,bzgs->zgs', w, N)[..., None])
    V = np.array([np.mean(v, 0).mean(2) for _, v in sorted(R.items())])      # vong x seed x CNN x cot
    return V if vong else V.mean(0)
p = tinh(); rng = np.random.default_rng(2026); B = np.array([tinh(rng) for _ in range(2000)])
print('seed x CNN, cot', COT)
for i, s in enumerate(sds):
    for j, g in enumerate(gs): print(s, g.split('_cbam')[0], p[i, j].round(4))
    print(s, 'TB', p[i].mean(0).round(4))
def ktc(ten, e, b): print(f'{ten:26s}{e:.4f} [{np.percentile(b, 2.5):.4f}, {np.percentile(b, 97.5):.4f}]')
m, M = p.mean((0, 1)), B.mean((1, 2))
for k, c in enumerate(COT): ktc('TB 3 seed ' + c, m[k], M[:, k])
ktc('gop - cnn', m[2] - m[0], M[:, 2] - M[:, 0]); ktc('gop - p3', m[2] - m[1], M[:, 2] - M[:, 1])
for j, g in enumerate(gs):
    q, Q = p[:, j].mean(0), B[:, :, j].mean(1); ktc(g.split('_cbam')[0] + ' gop - cnn', q[2] - q[0], Q[:, 2] - Q[:, 0])
t = p.mean(1); print('do lech chuan giua seed (cnn, p3, gop)', t.std(0, ddof=1).round(4)); print('gop > cnn:', (p[:, :, 2] > p[:, :, 0]).sum(), '/ 9; gop > p3:', (p[:, :, 2] > p[:, :, 1]).sum(), '/ 9')
print('gop theo vong x seed\n', tinh(vong=True).mean(2)[:, :, 2].round(3))
