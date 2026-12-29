"""Stochastic multi-site fisheries model and its HJB equation (article, Sections 2-3).

State y = (x_s, x_1, ..., x_L), biomass in units of UNIT tonnes (one school); efforts E in [0, Emax]^L.
Each instance (L = 2, 9, 99) has its own data: layout of the FADs, area, stocks, domain. They are independent.

  dy = f(y,E) dt + sigma(y,E) dW,   sigma sigma^T = V_Y = sum over transitions of rate * d d^T
  R_gamma = zeta(y) sum_i (p_i q_i x_i - c_i) E_i - gamma sum_i E_i^2
  Omega = { F(y) := sum_i z_i^Q < 1 },  z_i = (y_i - ybar_i)/a_i   (smooth, closure inside B_eps)
"""
import math
import numpy as np
import torch

UNIT = 5.0      # tonnes per unit of biomass
T = 1.0         # horizon (one season, in years)
EMAX = 50.0
EPS = 0.5       # truncation parameter epsilon of Assumption 3.1, in units

# Independent data sets. spacing: distance between neighbouring FADs (nautical miles); dens: open-sea carrying
# capacity per FAD cell (units); K, r, mis, p, xf: ranges of the FAD parameters; Q: exponent of the domain.
INSTANCES = {
    2: dict(grid=(1, 2), spacing=10.0, dens=60.0, K=[40.0, 32.0], r=[0.30, 0.25], mis=[2.0, 1.6], p=[1.5, 1.4],
            xf=[0.30, 0.35], Q=8, q=0.04, rs=0.8),
    9: dict(grid=(3, 3), spacing=12.0, dens=80.0, K=(44.0, 60.0), r=(0.25, 0.35), mis=(1.6, 2.4), p=(1.3, 1.7),
            xf=(0.25, 0.40), Q=12, q=0.04, rs=0.8),
    99: dict(grid=(9, 11), spacing=15.0, dens=100.0, K=(64.0, 88.0), r=(0.25, 0.35), mis=(1.6, 2.4), p=(1.3, 1.7),
             xf=(0.25, 0.40), Q=20, q=0.04, rs=0.8),
}
M0, LAM = 0.5, 15.0   # migration between neighbouring FADs at distance s: M0*exp(-(s-10)/LAM)


def make_params(L, gamma=5e-4, cutoff=True, dtype=torch.float64):
    I = INSTANCES[L]; rng = np.random.default_rng(100 + L)
    v = {}
    for k in ('K', 'r', 'mis', 'p', 'xf'):
        a = I[k]
        v[k] = np.array(a, float) if isinstance(a, list) else rng.uniform(a[0], a[1], L)
    nr, nc = I['grid']; s = I['spacing']
    pos = np.array([(c * s, r * s) for r in range(nr) for c in range(nc)], float)
    edges = [(i, j) for i in range(L) for j in range(i + 1, L) if np.hypot(*(pos[i] - pos[j])) < 1.01 * s]
    m0 = M0 * math.exp(-(s - 10.0) / LAM)
    K = v['K']; Ks = I['dens'] * L; d = L + 1
    m = np.zeros((d, d))
    m[1:, 0] = v['mis']; m[0, 1:] = v['mis'] * K / Ks
    for i, j in edges:
        m[1 + i, 1 + j] = m[1 + j, 1 + i] = m0
    Kall = np.r_[Ks, K]; rall = np.r_[I['rs'], v['r']]
    pu = v['p'] * UNIT; q = np.full(L, I['q'])
    ia = np.r_[np.zeros(L, int), np.array([1 + i for i, _ in edges], int)]
    ib = np.r_[np.arange(1, d), np.array([1 + j for _, j in edges], int)]
    P = dict(L=L, d=d, Kall=Kall, rall=rall, m=m, q=q, p=pu, c=pu * q * v['xf'] * K, cen=Kall / 2,
             half=Kall / 2 - EPS - 0.25, xstar=v['xf'] * K, mab=m[ia, ib], mba=m[ib, ia], mout=m.sum(1))
    P = {k: (torch.as_tensor(x, dtype=dtype) if isinstance(x, np.ndarray) else x) for k, x in P.items()}
    P.update(ia=torch.as_tensor(ia), ib=torch.as_tensor(ib), Q=I['Q'], gamma=gamma, cutoff=cutoff, pos=pos,
             edges=edges, area=nr * nc * s * s, spacing=s, m0=m0)
    P['eta'] = 0.5 * (1 - 0.9 ** (P['Q'] / d)) if L == 2 else 0.05   # width of the cut-off layer, in 1 - F
    P['S'] = float(T * ((P['p'] * P['q'] * P['cen'][1:] - P['c']).clamp(min=0) * EMAX).sum())
    return P


def zof(y, P):
    return (y - P['cen']) / P['half']


def Fq(y, P):
    return (zof(y, P) ** P['Q']).sum(-1)


def chi(s):
    u1 = (s - 1).clamp(min=0); u2 = (2 - s).clamp(min=0)
    g1 = torch.where(u1 > 0, torch.exp(-1 / u1.clamp(min=1e-6)), torch.zeros_like(u1))
    g2 = torch.where(u2 > 0, torch.exp(-1 / u2.clamp(min=1e-6)), torch.zeros_like(u2))
    return g1 / (g1 + g2)


def zeta(y, P):
    if not P['cutoff']:
        return torch.ones(y.shape[:-1], dtype=y.dtype)
    return chi((1 - Fq(y, P)) / P['eta'])


def fluxes(y, P):
    """gross flux on each edge (a,b): m_ab y_a + m_ba y_b, and net flux a -> b"""
    A = P['mab'] * y[..., P['ia']]; B = P['mba'] * y[..., P['ib']]
    return A, B


def drift0(y, P):
    """drift without fishing"""
    A, B = fluxes(y, P); net = A - B
    f = P['rall'] * y * (1 - y / P['Kall'])
    f = f.index_add(-1, P['ia'], -net).index_add(-1, P['ib'], net)
    return f


def birth(y, P):
    return P['rall'] * y * (1 - y / P['Kall'])


def cov0(y, P):
    """full matrix V_Y for E = 0"""
    A, B = fluxes(y, P); w = A + B; d = P['d']
    V = torch.zeros(y.shape[:-1] + (d, d), dtype=y.dtype)
    V[..., P['ia'], P['ib']] = -w; V[..., P['ib'], P['ia']] = -w
    diag = birth(y, P).index_add(-1, P['ia'], w).index_add(-1, P['ib'], w)
    return V + torch.diag_embed(diag)


def pcoef(y, P):
    return zeta(y, P)[..., None] * (P['p'] * P['q'] * y[..., 1:] - P['c'])


def control(y, grad, hdiag, P):
    """maximizer of the Hamiltonian: clamp (gamma > 0) or bang-bang (gamma = 0); grad, hdiag in physical variables"""
    x = y[..., 1:]
    k = pcoef(y, P) + P['q'] * x * (0.5 * hdiag[..., 1:] - grad[..., 1:])
    g = P['gamma']
    E = torch.where(k > 0, EMAX, 0.0).to(k.dtype) if g == 0 else (k / (2 * g)).clamp(0, EMAX)
    return E, k


def profit(y, E, P):
    return (pcoef(y, P) * E).sum(-1) - P['gamma'] * (E * E).sum(-1)


# ---------------------------------------------------------------- simulation
def em_step(y, E, P, dt, gen):
    """Euler-Maruyama, one Brownian motion per transition: covariance exactly V_Y(y,E)"""
    s = math.sqrt(dt); rn = lambda sh: torch.randn(sh, generator=gen, dtype=y.dtype)
    A, B = fluxes(y, P)
    y1 = y + drift0(y, P) * dt + birth(y, P).clamp(min=0).sqrt() * rn(y.shape) * s
    j = (A - B) * 0 + A.clamp(min=0).sqrt() * rn(A.shape) * s - B.clamp(min=0).sqrt() * rn(A.shape) * s
    y1 = y1.index_add(-1, P['ia'], -j).index_add(-1, P['ib'], j)
    cap = P['q'] * E * y[..., 1:]
    y1[..., 1:] += -cap * dt + cap.clamp(min=0).sqrt() * rn(cap.shape) * s
    return y1


def sample_ball(n, d, Q, gen=None, dtype=torch.float64):
    """uniform law on the unit l_Q ball (Barthe-Guedon-Mendelson-Naor) and cone measure on its boundary"""
    g = torch.distributions.Gamma(torch.tensor(1.0 / Q, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)).sample((n, d))
    s = torch.where(torch.rand(n, d) < 0.5, -1.0, 1.0)
    X = s * g ** (1.0 / Q)
    nr = (X.abs() ** Q).sum(-1, keepdim=True) ** (1.0 / Q)
    return (X / nr * torch.rand(n, 1, dtype=torch.float64) ** (1.0 / d)).to(dtype), (X / nr).to(dtype)
