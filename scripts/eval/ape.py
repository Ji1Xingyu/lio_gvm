#!/usr/bin/env python3
import numpy as np, sys
gt = np.loadtxt(sys.argv[1]); od = np.loadtxt(sys.argv[2])
toff = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
od = od[np.isfinite(od).all(1)]
t = od[:, 0] + toff
i = np.searchsorted(gt[:, 0], t).clip(1, len(gt) - 1)
i = np.where(np.abs(gt[i - 1, 0] - t) < np.abs(gt[i, 0] - t), i - 1, i)
ok = np.abs(gt[i, 0] - t) < 0.06
P = od[ok, 1:4]; Q = gt[i[ok], 1:4]; T = t[ok] - gt[0, 0]
def align(P, Q):
    mp, mq = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((Q - mq).T @ (P - mp))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rm = U @ D @ Vt
    return Rm, mq - Rm @ mp
print('odom poses %d, matched %d, odom span %.1f s (gt %.1f s), path len est %.1f m gt %.1f m' % (
    len(od), ok.sum(), od[-1, 0] - od[0, 0], gt[-1, 0] - gt[0, 0],
    np.linalg.norm(np.diff(P, axis=0), axis=1).sum(), np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()))
Rm, tv = align(P, Q); e = np.linalg.norm((P @ Rm.T + tv) - Q, axis=1)
print('APE full-align: rmse %.3f mean %.3f max %.3f' % (np.sqrt((e**2).mean()), e.mean(), e.max()))
m = T < T[0] + 20
Rm, tv = align(P[m], Q[m]); e = np.linalg.norm((P @ Rm.T + tv) - Q, axis=1)
print('err after aligning first 20 s, per 20 s window (mean m):')
print('  ' + ' '.join('%d-%ds:%.2f' % (a, a + 20, e[(T >= a) & (T < a + 20)].mean()) for a in range(0, int(T[-1]), 20) if ((T >= a) & (T < a + 20)).any()))
