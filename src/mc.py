"""Monte Carlo evaluation of feedback policies: J(pi) <= U(y0,0) for every admissible policy.
Policies: DGM feedback, FD feedback (L = 2) and four heuristics that do not use the HJB equation of the full problem:
  myopic      maximizes the instantaneous profit, ignores the future
  max         maximal effort everywhere
  constant    E_i = e for all i, the best constant e being found by Monte Carlo search
  threshold   E_i = Emax if x_i > theta x_i*, the best theta being found by Monte Carlo search
  decoupled   one HJB equation in dimension 1 per FAD (finite differences), inflows frozen at their mean path
The searches use other random numbers than the final evaluation.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M


def simulate(P, pol, N, nt=200, seed=1, y0=None, t0=0.0, series=False, keep=0):
    """returns J (per path), alive (still in Omega at T), time series"""
    g = torch.Generator().manual_seed(seed); y0 = P['cen'] if y0 is None else y0; y = y0.repeat(N, 1).clone(); n0 = int(round(t0 * nt)); dt = M.T / nt
    al = torch.ones(N, dtype=torch.bool); J = torch.zeros(N, dtype=torch.float64); zmax = torch.zeros(N, dtype=torch.float64); ts = {k: [] for k in ('t', 'x', 'E', 'J', 'in', 'xs', 'xtot', 'Etot')}; paths = []
    qs = torch.tensor([.05, .25, .5, .75, .95], dtype=torch.float64); ns = min(P['L'], 9)
    for n in range(n0, nt + 1):
        t = n * dt; E = pol(y, min(t, M.T - 1e-9))
        if series and (n % (nt // 100) == 0 or n == nt):
            ts['t'].append(t); ts['in'].append(float(al.double().mean())); ts['J'].append(torch.quantile(J, qs).tolist() + [float(J.mean())]); Y, e = y[al], E[al]
            ts['xs'].append(torch.quantile(Y[:, 0], qs).tolist()); ts['x'].append(torch.quantile(Y[:, 1:1 + ns], qs, dim=0).T.tolist())
            ts['E'].append(e[:, :ns].mean(0).tolist()); ts['xtot'].append(torch.quantile(Y[:, 1:].mean(1), qs).tolist()); ts['Etot'].append(torch.quantile(e.mean(1), qs).tolist() + [float(e.mean())])
            if keep: paths.append(y[:keep].clone())
        if n == nt: break
        J += al * M.profit(y, E, P) * dt; y1 = M.em_step(y, E, P, dt, g); zn = M.Fq(y1, P); al = al & (zn < 1)
        zmax = torch.where(al, torch.maximum(zmax, zn.clamp(min=0) ** (1 / P['Q'])), zmax); y = torch.where(al[:, None], y1, y0)
    ts['zmax_q'] = torch.quantile(zmax, torch.tensor([.5, .95, .99, 1.0], dtype=torch.float64)).tolist()
    if keep: ts['paths'] = torch.stack(paths).tolist()
    return J, al, ts


def myopic(P):
    if P['gamma'] == 0: return lambda y, t: M.EMAX * (M.pcoef(y, P) > 0).double()
    return lambda y, t: (M.pcoef(y, P) / (2 * P['gamma'])).clamp(0, M.EMAX)
def maxeff(P): return lambda y, t: torch.full((len(y), P['L']), M.EMAX, dtype=y.dtype)
def constant(P, e): return lambda y, t: torch.full((len(y), P['L']), float(e), dtype=y.dtype)
def threshold(P, th): return lambda y, t: M.EMAX * (y[:, 1:] > th * P['xstar']).to(y.dtype)


def search(P, fam, grid, N, seed=77):
    r = [(float(simulate(P, fam(P, v), N, nt=100, seed=seed)[0].mean()), float(v)) for v in grid]
    return max(r)[1], r


class Decoupled:
    """u_i(x,t): du/dt + b_i(x,t) u' + 1/2 s_i(x,t) u'' + max_E [...] = 0 in dimension 1, inflow a_i(t) = sum_j m_ji x_j(t)
    frozen at its mean path under the current policy; fixed point on the mean paths. Not an approximation with guarantees."""
    def __init__(self, P, n=161, iters=6, N=400):
        self.P = P; L = P['L']; K = P['Kall'][1:]; self.n, self.nt = n, None; self.x = torch.linspace(0, 1, n, dtype=torch.float64)[None] * K[:, None]
        h = (K / (n - 1))[:, None]; mout = P['mout'][1:, None]; r = P['rall'][1:, None]; x = self.x; q = P['q'][:, None]; self.h = h
        rate = float(((r * x + mout * x + q * M.EMAX * x + 400) / h**2 + 1).max()); self.ns = ns = int(min(max(400, rate), 20000)); dt = M.T / ns
        self.th = torch.full((L, 101), 1.3, dtype=torch.float64) * P['xstar'][:, None]; self.val = None
        for _ in range(iters):
            s = {}; ys = []
            simulate(P, lambda y, t: (ys.append(y.mean(0)), self(y, t))[1], N, nt=100, seed=5); Y = torch.stack(ys)           # mean paths, 101 x d
            a = Y @ P['m'][:, 1:]; u = torch.zeros(L, n, dtype=torch.float64); th = torch.zeros(L, 101, dtype=torch.float64); g = P['gamma']
            import scipy.linalg as sl
            nn = 1000; dt = M.T / nn                                                                                    # implicit in the linear part
            for k in range(nn, 0, -1):
                ai = a[min(k // (nn // 100), 100)][:, None]; b = r * x * (1 - x / K[:, None]) + ai - mout * x; v = r * x * (1 - x / K[:, None]) + ai + mout * x
                up = torch.zeros_like(u); up[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2 * h); up[:, 0] = up[:, 1]; up[:, -1] = up[:, -2]
                upp = torch.zeros_like(u); upp[:, 1:-1] = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / h**2
                c = P['p'][:, None] * q * x - P['c'][:, None] + q * x * (0.5 * upp - up); E = (c / (2 * max(g, 1e-9))).clamp(0, M.EMAX); src = c * E - g * E**2
                A = 0.5 * v / h**2; Bp = b.clamp(min=0) / h; Bm = (-b).clamp(min=0) / h; lo = A + Bm; hi = A + Bp; lo[:, 0] = 0; hi[:, -1] = 0; A0 = lo + hi
                rhs = u + dt * src; new = []
                for i in range(L):
                    ab = np.zeros((3, n)); ab[0, 1:] = -dt * hi[i, :-1].numpy(); ab[1] = 1 + dt * A0[i].numpy(); ab[2, :-1] = -dt * lo[i, 1:].numpy(); new.append(sl.solve_banded((1, 1), ab, rhs[i].numpy()))
                u = torch.as_tensor(np.array(new))
                if (k - 1) % (nn // 100) == 0: th[:, (k - 1) // (nn // 100)] = self._thr(c, x)
            th[:, 100] = P['xstar']; self.th = 0.5 * self.th + 0.5 * th if _ < iters - 1 else th
        self.val = u

    def _thr(self, c, x):                                    # switching biomass: first sign change of the coefficient
        pos = (c > 0) & (x > 0.5 * self.P['xstar'][:, None]); i = pos.double().argmax(1); return x[torch.arange(len(x)), i]

    def __call__(self, y, t): return M.EMAX * (y[:, 1:] > self.th[:, int(min(t, 1) * 100)]).to(y.dtype)


def main():
    ap = argparse.ArgumentParser(); A = lambda n, d: ap.add_argument('--' + n, type=type(d), default=d)
    A('L', 2); A('gamma', 5e-4); A('nocut', 0); A('N', 4000); A('nt', 200); A('net', ''); A('fd', ''); A('out', ''); A('heur', 1); A('threads', 0); a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    P = M.make_params(a.L, gamma=a.gamma, cutoff=not a.nocut); res = dict(L=a.L, N=a.N, nt=a.nt, policies={}, search={}); pol = []
    if a.fd:
        import fdref; R = fdref.Ref(a.fd); pol.append(('fd', lambda y, t: M.control(y, *R.derivs(y, t), P)[0])); res['U0'] = float(R.value(P['cen'][None], 0.)[0])
    if a.net:
        import dgm; s, _ = dgm.load(a.net, torch.float32); pol.append(('dgm', lambda y, t: s.policy(y.float(), t, 1000 if a.L < 50 else 250).double())); res['f0'] = float(s.value(P['cen'][None].float(), 0.).detach()[0])
    if a.heur:
        Ns = min(a.N, 1000); t0 = time.time(); res['time'] = {}
        for nm, fam, grid in (('threshold', threshold, np.arange(1.0, 2.01, 0.1)), ('constant', constant, np.arange(0, 51, 5.0))):
            v, r = search(P, fam, grid, Ns)
            if nm == 'threshold': v, r2 = search(P, fam, np.arange(v - .08, v + .081, .02), Ns); r += r2
            res['search'][nm] = dict(best=v, grid=r); pol.append((nm, fam(P, v))); res['time'][nm] = time.time() - t0; t0 = time.time()
        D = Decoupled(P); pol.append(('decoupled', D)); res['time']['decoupled'] = time.time() - t0; pol += [('myopic', myopic(P)), ('max', maxeff(P))]
    for nm, p in pol:
        t0 = time.time(); J, al, ts = simulate(P, p, a.N, a.nt, series=True, keep=3)
        res['policies'][nm] = dict(J=float(J.mean()), ci=float(1.96 * J.std() / a.N**.5), inside=float(al.double().mean()), time=time.time() - t0, ts=ts, Js=J[:2000].tolist())
        print('%-10s J = %.2f +- %.2f  inside %.4f  max|z| %.2f  (%.0f s)' % (nm, J.mean(), 1.96 * J.std() / a.N**.5, al.double().mean(), ts['zmax_q'][3], time.time() - t0), flush=True)
    if 'f0' in res: print('f(y0,0) =', res['f0'], {k: v['best'] for k, v in res['search'].items()})
    if a.out: os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, 'w'))


if __name__ == '__main__': main()
