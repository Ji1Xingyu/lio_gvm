#!/usr/bin/env python3
import numpy as np, sys
def q2R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def toT(a):
    T = np.tile(np.eye(4), (len(a), 1, 1))
    for i, r in enumerate(a): T[i, :3, :3] = q2R(r[4:8]); T[i, :3, 3] = r[1:4]
    return T
def inv(T):
    I = np.eye(4); I[:3, :3] = T[:3, :3].T; I[:3, 3] = -T[:3, :3].T @ T[:3, 3]; return I
def ang(R): return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
gt = np.loadtxt(sys.argv[1]); od = np.loadtxt(sys.argv[2]); toff = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
skip = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
gt = gt[gt[:, 0] >= gt[0, 0] + skip]
od = od[np.isfinite(od).all(1)]; t = od[:, 0] + toff
i = np.searchsorted(gt[:, 0], t).clip(1, len(gt) - 1)
i = np.where(np.abs(gt[i - 1, 0] - t) < np.abs(gt[i, 0] - t), i - 1, i)
ok = np.abs(gt[i, 0] - t) < 0.06
G = toT(gt[i[ok]]); E = toT(od[ok]); n = len(G)
d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))])
out = []
def logR(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    return np.zeros(3) if a < 1e-9 else a / (2 * np.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
Pa, Pb = [], []
for a in range(0, n, 10):
    b = np.searchsorted(d, d[a] + 50)
    if b >= n: break
    Dg = inv(G[a]) @ G[b]; De = inv(E[a]) @ E[b]
    Pa.append(De[:3, 3]); Pb.append(Dg[:3, 3]); Pa.append(50 * logR(De[:3, :3])); Pb.append(50 * logR(Dg[:3, :3]))
Xr = np.eye(3)
if len(Pa) > 20:
    U, S, Vt = np.linalg.svd(np.array(Pb).T @ np.array(Pa)); Xr = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
for name, lens in (('KITTI 100-800m', range(100, 801, 100)), ('short 20-200m', (20, 50, 100, 150, 200))):
    te, re, cnt = [], [], 0
    for L in lens:
        for a in range(0, n, 10):
            b = np.searchsorted(d, d[a] + L)
            if b >= n: break
            D = inv(inv(G[a]) @ G[b]) @ (inv(E[a]) @ E[b])
            te.append(np.linalg.norm(D[:3, 3]) / L); re.append(ang(D[:3, :3]) / L); cnt += 1
    if cnt: out.append('%s: ATE %.3f %%  ARE %.4f deg/10m  (%d segments)' % (name, 100 * np.mean(te), 10 * np.mean(re), cnt))
    tc = []
    for L in lens:
        for a in range(0, n, 10):
            b = np.searchsorted(d, d[a] + L)
            if b >= n: break
            tc.append(np.linalg.norm((inv(G[a]) @ G[b])[:3, 3] - Xr @ (inv(E[a]) @ E[b])[:3, 3]) / L)
    if tc: out.append('%s, body-frame rotation offset (%.2f deg) removed: ATE %.3f %%' % (name, ang(Xr), 100 * np.mean(tc)))
A = G[0] @ inv(E[0])
e = np.array([np.linalg.norm((A @ E[k])[:3, 3] - G[k, :3, 3]) for k in range(n)])
r = np.array([ang(G[k, :3, :3].T @ (A @ E[k])[:3, :3]) for k in range(n)])
print('matched %d poses, gt path %.1f m' % (n, d[-1]))
for o in out: print(o)
print('origin-aligned: pos err mean %.3f m  rmse %.3f m  max %.3f m  final %.3f m  (mean = %.3f %% of path); rot err mean %.2f deg max %.2f deg' % (
    e.mean(), np.sqrt((e**2).mean()), e.max(), e[-1], 100 * e.mean() / d[-1], r.mean(), r.max()))
