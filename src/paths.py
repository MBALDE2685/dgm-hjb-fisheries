"""Residual along the paths controlled by the feedback of a network, started from y0 at t = 0 (path-wise error estimate).
With f = 0 on the parabolic boundary, Ito's formula gives  J(E_f) = f(y0,0) + E int_0^tau e dt,  and
f(y0,0) - U(y0,0) <= E int_0^tau e^- dt. The two sides are computed on the same paths."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, dgm
ap = argparse.ArgumentParser(); A = lambda n, d: ap.add_argument('--' + n, type=type(d), default=d); A('net', ''); A('N', 1000); A('nt', 100); A('out', ''); a = ap.parse_args()
s, C = dgm.load(a.net); P = s.P; g = torch.Generator().manual_seed(2024); y = P['cen'].repeat(a.N, 1); al = torch.ones(a.N, dtype=torch.bool); dt = M.T / a.nt; ch = 1000 if P['L'] < 50 else 100
J, I, Ia, Im = [torch.zeros(a.N, dtype=torch.float64) for _ in range(4)]
for n in range(a.nt):
    tt = (n + 0.5) * dt; e, E = [], []
    with torch.no_grad():
        for i in range(0, a.N, ch):
            r, D = s.residual(y[i:i + ch], torch.full((len(y[i:i + ch]),), n * dt, dtype=y.dtype)); e.append(r); E.append(D['E'])
    e, E = torch.cat(e), torch.cat(E); J += al * M.profit(y, E, P) * dt; I += al * e * dt; Ia += al * e.abs() * dt; Im += al * (-e).clamp(min=0) * dt
    y1 = M.em_step(y, E, P, dt, g); al = al & (M.Fq(y1, P) < 1); y = torch.where(al[:, None], y1, P['cen'])
m = lambda v: (float(v.mean()), float(1.96 * v.std() / a.N ** .5)); f0 = float(s.value(P['cen'][None], 0.).detach()[0])
r = dict(L=P['L'], N=a.N, nt=a.nt, f0=f0, J=m(J), int_e=m(I), int_abs=m(Ia), int_neg=m(Im), JmI=m(J - I), inside=float(al.double().mean()))
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(r, open(a.out, 'w')); print(r)
