"""Data of the figures and tables for a trained network.
  python post.py --net ../results/runs/L2 --out ../results/post/L2.json [--fd ../results/fd/fd_ref_h0.25.npy]
"""
import argparse, glob, json, os, re, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, dgm, fdref

ap = argparse.ArgumentParser(); A = lambda n, d: ap.add_argument('--' + n, type=type(d), default=d)
A('net', ''); A('out', ''); A('fd', ''); A('n', 20000); A('snap', 1); A('threads', 0); A('light', 0); a = ap.parse_args()
if a.threads: torch.set_num_threads(a.threads)
s, C = dgm.load(a.net); P = s.P; L, d, Q = C['L'], P['d'], P['Q']; c, h = P['cen'], P['half']; CH = 2000 if L < 50 else 100
torch.manual_seed(4242); res = dict(L=L, args=C, S=s.S, npar=sum(p.numel() for p in s.net.parameters()))


def ev(y, t):
    """value, first effort components and residual at the points y, time(s) t"""
    o = []
    with torch.no_grad():
        for i in range(0, len(y), CH):
            yy = y[i:i + CH]; tt = torch.full((len(yy),), float(t), dtype=y.dtype) if np.isscalar(t) else t[i:i + CH]
            e, D = s.residual(yy, tt); o.append((D['f'], D['E'], e, D['grad'], D['hd']))
    return [torch.cat([x[j] for x in o]) for j in range(5)]


R = fdref.Ref(a.fd) if a.fd else None
# ---- sections of the value function and of the feedback (other compartments at mid-capacity)
nx, ntt = 121, 41; tt = np.linspace(0, 1, ntt); res['sections'] = {}
for i in ([0, 1, 2] if L == 2 else [0, 1, L]):
    x = torch.linspace(float(c[i] - h[i]), float(c[i] + h[i]), nx, dtype=c.dtype); y = c.repeat(nx, 1); y[:, i] = x; F, E, U, UE = [], [], [], []
    for t in tt:
        v = ev(y, t); F.append(v[0].tolist()); E.append(v[1][:, max(i - 1, 0)].tolist())
        if R: U.append(R.value(y, t).tolist()); UE.append(M.control(y, *R.derivs(y, t), P)[0][:, max(i - 1, 0)].tolist())
    res['sections'][str(i)] = dict(x=x.tolist(), t=tt.tolist(), f=F, E=E, U=U, UE=UE, K=float(P['Kall'][i]), xstar=float(P['xstar'][i - 1]) if i else None)
# ---- all FADs at the same fraction of their capacity (collective section), and maps (x_1, x_2)
fr = torch.linspace(0.05, 0.95, nx, dtype=c.dtype); y = c.repeat(nx, 1); y[:, 1:] = fr[:, None] * P['Kall'][1:]; k = M.Fq(y, P) < 1
F, E, U = [], [], []
for t in tt:
    v = ev(y, t); F.append(torch.where(k, v[0], float('nan')).tolist()); E.append(v[1].mean(1).tolist())
    if R: U.append(R.value(y, t).tolist())
res['collective'] = dict(frac=fr.tolist(), t=tt.tolist(), f=F, E=E, U=U)
ng = 61; j2 = 2; g1, g2 = [torch.linspace(float(c[i] - h[i]), float(c[i] + h[i]), ng, dtype=c.dtype) for i in (1, j2)]; X, Y = torch.meshgrid(g1, g2, indexing='ij')
y = c.repeat(ng * ng, 1); y[:, 1] = X.reshape(-1); y[:, j2] = Y.reshape(-1); k = M.Fq(y, P) < 1; res['maps'] = dict(x1=g1.tolist(), x2=g2.tolist(), xstar=P['xstar'][:2].tolist())
nan = lambda v: torch.where(k, torch.as_tensor(v, dtype=c.dtype), float('nan')).reshape(ng, ng).tolist()
for t in (0.0, 0.5, 0.75):
    v = ev(y, t); m = dict(f=nan(v[0]), E1=nan(v[1][:, 0]), E2=nan(v[1][:, 1]))
    if R: u = R.derivs(y, t); q = M.control(y, *u, P)[0]; m.update(U=nan(R.value(y, t)), UE1=nan(q[:, 0]), UE2=nan(q[:, 1]))
    res['maps'][str(t)] = m
# ---- residual and errors on independent samples: uniform in Omega, and visited region
n = a.n if L < 50 else min(a.n, 1500); z, zb = M.sample_ball(n, d, Q); yu = c + h * z; tu = torch.rand(n, dtype=c.dtype); yp, tp = dgm.path_pool(P, 4000 if L < 50 else 300, seed=31415, spread=0.5)
i = torch.randperm(len(yp))[:n]; yp, tp = yp[i], tp[i]; res['levels'] = []; res['samples'] = {}
rz = lambda y: M.Fq(y, P) ** (1 / Q)
Du, Dp = ev(yu, tu), ev(yp, tp); ru, rp = rz(yu), rz(yp)
for nm, D, r in (('omega', Du, ru), ('paths', Dp, rp)):
    e = D[2].abs(); res['samples'][nm] = dict(rms=float(e.pow(2).mean().sqrt()), q99=float(e.quantile(.99)), max=float(e.max()), r=r[:4000].tolist(), e=e[:4000].tolist(),
        grad=float(D[3].norm(dim=1).max()), profile=[(float(lo), float(e[(r >= lo) & (r < lo + .1)].pow(2).mean().sqrt()), float(e[(r >= lo) & (r < lo + .1)].max())) for lo in np.arange(0, 1, .1) if ((r >= lo) & (r < lo + .1)).sum() > 5])
if R:
    zi, _ = M.sample_ball(n, d, Q); times = np.linspace(0, 1, 21)[:-1]
    for mu in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        yi = c + h * (1 - mu) * zi; yb = c + h * (1 - mu) * zb; ti = torch.rand(n, dtype=c.dtype); e = ev(yi, ti)[2]
        with torch.no_grad():
            err = [np.abs(s.value(yi[:5000], t).numpy() - R.value(yi[:5000], t)) for t in times]; eb = [np.abs(s.value(yb[:5000], t).numpy() - R.value(yb[:5000], t)).max() for t in times] if mu else [0.0]
            rel = float(np.sqrt((err[0] ** 2).mean() / (R.value(yi[:5000], 0.) ** 2).mean()))
        dl = float(e.abs().max()); b = float(max(eb)); res['levels'].append(dict(mu=mu, delta=dl, rms=float(e.pow(2).mean().sqrt()), b=b, bound=b + M.T * dl, sup=float(max(x.max() for x in err)), rel=rel))
    res['err_t'] = [(float(t), float(np.sqrt(((s.value(yp, t).detach().numpy() - R.value(yp, t)) ** 2).mean() / (R.value(yp, t) ** 2).mean())), float(np.abs(s.value(yp, t).detach().numpy() - R.value(yp, t)).max())) for t in times]
    res['U0'] = float(R.value(c[None], 0.)[0])
res['f0'] = float(s.value(c[None], 0.).detach()[0]); res['f0_t'] = [(float(t), float(s.value(c[None], float(t)).detach()[0]), float(R.value(c[None], float(t))[0]) if R else None) for t in tt]
# ---- snapshots of the training: residual, bound and error (convergence of Section 4)
if a.snap and R:
    res['snap'] = []; mu = 0.2; yi = c + h * (1 - mu) * zi[:4000]; yb = c + h * (1 - mu) * zb[:4000]; ti = torch.rand(4000, dtype=c.dtype); net = {k: v.clone() for k, v in s.net.state_dict().items()}
    for f in sorted(glob.glob(f'{a.net}/net_*.pt')):
        s.net.load_state_dict(torch.load(f)); s.net.double(); e = ev(yi, ti)[2]
        with torch.no_grad():
            er = max(np.abs(s.value(yi, t).numpy() - R.value(yi, t)).max() for t in times[::4]); eb = max(np.abs(s.value(yb, t).numpy() - R.value(yb, t)).max() for t in times[::4])
        res['snap'].append(dict(k=int(re.findall(r'net_(\d+)', f)[0]), rms=float(e.pow(2).mean().sqrt()), delta=float(e.abs().max()), b=float(eb), sup=float(er)))
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, 'w')); print(a.out, 'f0', res['f0'], {k: (round(v['rms'], 2), round(v['max'], 1)) for k, v in res['samples'].items()}, [(l['mu'], round(l['bound'], 1), round(l['sup'], 2), round(l['rel'], 4)) for l in res['levels']])
