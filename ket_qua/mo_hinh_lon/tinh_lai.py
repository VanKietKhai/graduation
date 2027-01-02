"""Tinh lai bang so sanh 3 CNN lon voi 3 CNN nho tu quyet dinh tung ban ghi (luat: src/model/quy_tac_mo_hinh_lon.json).
Chay tu goc repo: python ket_qua/mo_hinh_lon/tinh_lai.py"""
import json, numpy as np, pandas as pd

Q = json.load(open('src/model/quy_tac_mo_hinh_lon.json', encoding='utf-8'))
CAP, SNR, COT = list(Q['cap'].items()), ['clean', '10', '5', '0'], ['cnn', 'p3', 'gop']
d = pd.concat([pd.read_csv(p, dtype={'snr': str}) for p in ('ket_qua/trong_mien/p3_p2_ban_ghi_test.csv.gz', 'ket_qua/mo_hinh_lon/ban_ghi_mo_hinh_lon.csv.gz')])
d['m'] = d.group.str.split('_cbam').str[0]
for c in COT: d['o_' + c] = (d[c] == d.label_id) * 1.
O = ['o_' + c for c in COT]
f = pd.read_csv('src/pipeline/files_folds.csv', low_memory=False)
d['b'] = d.file.map(dict(zip(f.dataset.str.lower() + '/' + f.file.astype(str).str.replace(r'\.\w+$', '', regex=True), f.dataset + ':' + f.group.astype(str))))
assert d.b.notna().all()
def diem(x): return x.groupby(['m', 'round', 'snr', 'dataset'])[O].mean().groupby(['m', 'round', 'snr']).mean().groupby(['m', 'round']).mean()
c = d[d.snr.isin(SNR)]
V = diem(c); P = V.groupby('m').mean(); M = [m for k in CAP for m in k]
print('sach..0 dB (so chinh)\n', P.loc[M].round(4)); print('-5, -10 dB\n', diem(d[d.snr.isin(['-5', '-10'])]).groupby('m').mean().loc[M].round(4))
print('CNN + P3 theo vong\n', V.o_gop.unstack().loc[M].round(3))
# bootstrap theo vong bi, phan tang vong x bo
T = {}
for k, x in c.groupby(['round', 'dataset']):
    g = x.groupby(['b', 'm', 'snr'])[O].agg(['sum', 'count'])
    i = pd.MultiIndex.from_product([sorted(x.b.unique()), M, SNR]); g = g.reindex(i); n = len(i.levels[0])
    T[k] = np.stack([g[o]['sum'].to_numpy().reshape(n, 6, 4) for o in O], -1), g[O[0]]['count'].to_numpy().reshape(n, 6, 4)
rng, B = np.random.default_rng(Q['seed_bootstrap']), []
for _ in range(Q['B']):
    R = {}
    for (r, _b), (A, N) in T.items():
        w = np.bincount(rng.integers(0, len(A), len(A)), minlength=len(A))
        R.setdefault(r, []).append(np.einsum('b,bgsk->gsk', w, A) / np.einsum('b,bgs->gs', w, N)[..., None])
    B.append(np.mean([np.mean(v, 0) for v in R.values()], 0).mean(1))
B, D = np.array(B), []
for i, (n, l) in enumerate(CAP): D.append((f'{l} - {n}', P.loc[l].values - P.loc[n].values, B[:, 2 * i + 1] - B[:, 2 * i]))
D.append(('TB 3 cap', np.mean([x[1] for x in D], 0), np.mean([x[2] for x in D], 0)))
for t, e, b in D:
    for j in (0, 2):
        lo, hi = np.percentile(b[:, j], [2.5, 97.5]); kl = ('TOT HON' if e[j] >= Q['nguong'] and lo > 0 else 'CHUA CHUNG MINH DUOC tot hon') if j == 2 else ''
        print(f'{t:34s}{COT[j]:4s}{e[j]:+.4f} [{lo:+.4f}, {hi:+.4f}] {kl}')
