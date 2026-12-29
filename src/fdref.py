"""Finite-difference reference solutions for L = 2 (C kernel fd3.c, compiled at first use).
  python fdref.py --name ref --h 0.5 [--gamma 5e-4] [--nocut 1] --out ../results/fd
"""
import argparse, ctypes, json, os, subprocess, sys, time, threading
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
HERE = os.path.dirname(os.path.abspath(__file__))


def lib():
    so = os.path.join(HERE, 'fd3.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(os.path.join(HERE, 'fd3.c')):
        subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-shared', '-fPIC', '-o', so, os.path.join(HERE, 'fd3.c'), '-lm'])
    return ctypes.CDLL(so)


def solve(P, h, nsave=21, verbose=False):
    """U on the grid at the times t = j/(nsave-1), j = 0..nsave-1 (float32 array, first index = time)"""
    c, a = P['cen'].numpy(), P['half'].numpy()
    ax = [c[i] + h * np.arange(-int(np.ceil(a[i] / h)) - 1, int(np.ceil(a[i] / h)) + 2) for i in range(3)]
    Y = torch.as_tensor(np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3))
    ins, zt, rate = [], [], 0.0
    for i in range(0, len(Y), 1000000):
        y = Y[i:i + 1000000]; k = M.Fq(y, P) < 1; ins.append(k); zt.append(M.zeta(y, P).float())
        if k.any():
            v = y[k]; A, B = M.fluxes(v, P); cap = P['q'] * M.EMAX * v[:, 1:]
            rate = max(rate, float(((M.birth(v, P).sum(1) + (A + B).sum(1) + cap.sum(1)) / h**2).max()))
    ins = torch.cat(ins).numpy().astype(np.uint8); zt = torch.cat(zt).numpy()
    nt = int(np.ceil(M.T * rate / 0.95)); nt = int(np.ceil(nt / (nsave - 1)) * (nsave - 1))
    m = P['m'].numpy(); K = P['Kall'].numpy(); r = P['rall'].numpy(); q = P['q'].numpy()
    par = np.r_[K, r, m[0, 1], m[0, 2], m[1, 0], m[2, 0], m[1, 2], m[2, 1], q, M.EMAX, P['gamma']].astype(float)
    n = [len(x) for x in ax]; N = int(np.prod(n)); out = np.zeros((nsave, N), np.float32); work = np.zeros(2 * N)
    save = np.arange(nsave, dtype=np.int64) * (nt // (nsave - 1)); prog = ctypes.c_long(0)
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    if verbose: print('grid', n, 'inside', int(ins.sum()), 'steps', nt, flush=True)
    t0 = time.time()
    pq = (P['p'] * P['q']).numpy(); cc = P['c'].numpy()
    th = threading.Thread(target=lambda: lib().fd_solve(*[ctypes.c_int(x) for x in n], ctypes.c_double(h), p(ax[0]), p(ax[1]), p(ax[2]), p(ins), p(zt),
        p(par), p(pq), p(cc), ctypes.c_double(M.T), ctypes.c_long(nt), ctypes.c_int(nsave), p(save), p(out), p(work), ctypes.byref(prog)))
    th.start()
    while th.is_alive():
        th.join(20)
        if verbose and th.is_alive(): print(f'step {prog.value}/{nt} {time.time()-t0:.0f}s', flush=True)
    U = out.reshape([nsave] + n)[::-1].copy()       # index j <-> t = j/(nsave-1)
    return dict(ax=ax, h=h, U=U, inside=ins.reshape(n).astype(bool), steps=nt, time=time.time() - t0)


class Ref:
    """interpolation of the FD solution and of its derivatives (trilinear in space, linear in time)"""
    def __init__(self, path_or_sol):
        s = np.load(path_or_sol, allow_pickle=True).item() if isinstance(path_or_sol, str) else path_or_sol
        self.ax, self.h, self.U, self.inside, self.info = s['ax'], s['h'], s['U'], s['inside'], s
        self.nt = len(self.U) - 1

    def _idx(self, y):
        y = np.asarray(y, float); I, W = [], []
        for i in range(3):
            s = (y[:, i] - self.ax[i][0]) / self.h; k = np.clip(np.floor(s).astype(int), 1, len(self.ax[i]) - 3); I.append(k); W.append(s - k)
        return I, W

    def _tri(self, j, I, W, di=(0, 0, 0)):
        U = self.U[j]; o = 0.0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = (W[0] if a else 1 - W[0]) * (W[1] if b else 1 - W[1]) * (W[2] if c else 1 - W[2])
                    o = o + w * U[I[0] + a + di[0], I[1] + b + di[1], I[2] + c + di[2]]
        return o

    def _time(self, t, f):
        s = min(max(t / M.T * self.nt, 0), self.nt); j = min(int(s), self.nt - 1); w = s - j
        return (1 - w) * f(j) + (w * f(j + 1) if w > 0 else 0)

    def value(self, y, t):
        I, W = self._idx(y); return self._time(t, lambda j: self._tri(j, I, W))

    def derivs(self, y, t):
        I, W = self._idx(y); h = self.h; e = np.eye(3, dtype=int)
        def f(j):
            c = self._tri(j, I, W); g, d = [], []
            for i in range(3):
                u, l = self._tri(j, I, W, e[i]), self._tri(j, I, W, -e[i]); g.append((u - l) / (2 * h)); d.append((u - 2 * c + l) / h**2)
            return np.stack([np.stack(g, 1), np.stack(d, 1)])
        r = self._time(t, f); return torch.as_tensor(r[0]), torch.as_tensor(r[1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='ref'); ap.add_argument('--h', type=float, default=0.5); ap.add_argument('--gamma', type=float, default=5e-4)
    ap.add_argument('--nocut', type=int, default=0); ap.add_argument('--out', default='../results/fd'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = M.make_params(2, gamma=a.gamma, cutoff=not a.nocut)
    s = solve(P, a.h, verbose=True); R = Ref(s); y0 = P['cen'][None]
    info = dict(name=a.name, h=a.h, gamma=a.gamma, nocut=a.nocut, nodes=int(s['inside'].sum()), steps=s['steps'], time=s['time'],
                threads=int(os.environ.get('OMP_NUM_THREADS', os.cpu_count())), U0=float(R.value(y0, 0.0)[0]), Umax=float(s['U'][0].max()))
    np.save(f'{a.out}/fd_{a.name}_h{a.h}.npy', s, allow_pickle=True); json.dump(info, open(f'{a.out}/fd_{a.name}_h{a.h}.json', 'w')); print(info)
