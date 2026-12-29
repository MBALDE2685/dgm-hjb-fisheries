"""Constants of the three instances: alpha_eps (Theorem 3.2), smallest eigenvalue, M_f, M_V, M_R (sampled)."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=''); a = ap.parse_args(); R = {}
for L in (2, 9, 99):
    torch.manual_seed(7); P = M.make_params(L); d, n = P['d'], 20000 if L < 50 else 3000; z, zb = M.sample_ball(n // 2, d, P['Q']); y = P['cen'] + P['half'] * torch.cat([z, zb]); n = len(y)
    x = y[:, 1:]; f0, V0, pc = M.drift0(y, P), M.cov0(y, P), M.pcoef(y, P); lam, mf, mv, mr = 1e9, 0., 0., 0.
    for k in range(6):                                   # efforts at vertices of U
        E = M.EMAX * (torch.zeros(n, L) if k == 0 else torch.ones(n, L) if k == 1 else (pc > 0) if k == 2 else (torch.rand(n, L) < .5)).double()
        cap = P['q'] * E * x; f = f0.clone(); f[:, 1:] -= cap; V = V0 + torch.diag_embed(torch.cat([torch.zeros(n, 1, dtype=torch.float64), cap], 1))
        lam = min(lam, float(torch.linalg.eigvalsh(V)[:, 0].min())); mf = max(mf, float(f.norm(dim=1).max())); mv = max(mv, .5 * float(V.flatten(1).norm(dim=1).max())); mr = max(mr, float(M.profit(y, E, P).abs().max()))
    R[L] = dict(alpha=float(M.EPS**2 * (P['rall'] / P['Kall']).min()), lam=lam, Mf=mf, MV=mv, MR=mr, reg=5e-4 * L * M.EMAX**2, S=P['S'], Ks=float(P['Kall'][0]) * M.UNIT,
                Kmin=float(P['Kall'][1:].min()) * M.UNIT, Kmax=float(P['Kall'][1:].max()) * M.UNIT, m0=P['m0'], eta=P['eta'], edges=len(P['edges']), area=P['area']); print(L, R[L])
if a.out: json.dump(R, open(a.out, 'w'), indent=1)
