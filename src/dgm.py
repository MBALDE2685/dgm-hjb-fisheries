"""Deep Galerkin Method for the fisheries HJB equation (article, Section 4).

f(y,t) = S (1 - tau) (1 - F(y)) N(z, tau): terminal and lateral conditions imposed by the architecture (--hard 1), or
f = S N with the full loss (--hard 0). N is the DGM network (tanh activations and gates).

The derivatives needed by the residual are propagated forward through the network together with the values:
d_tau f, grad f, the diagonal of the Hessian and tr(V_Y(y,0) Hess f). No Hessian is formed, and the sparsity of V_Y
(migrations only between the sea and the FADs and between neighbouring FADs) is used, so that one residual costs about
2d + 2 evaluations of the network.
"""
import argparse, json, math, os, signal, sys, time
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M


class DGMNet(nn.Module):
    def __init__(self, din, width, layers):
        super().__init__(); self.layers, self.width = layers, width
        self.inp = nn.Linear(din, width)
        self.U = nn.ModuleList([nn.Linear(din, 4 * width) for _ in range(layers)])                  # Z, G, R, H
        self.W = nn.ModuleList([nn.Linear(width, 3 * width, bias=False) for _ in range(layers)])    # Z, G, R
        self.WH = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(layers)])
        self.out = nn.Linear(width, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        for U in self.U:                                  # each gate initialized separately
            for g in range(4): nn.init.xavier_normal_(U.weight.data[g * width:(g + 1) * width])

    def forward(self, x):
        w = self.width; S = torch.tanh(self.inp(x))
        for U, W, WH in zip(self.U, self.W, self.WH):
            u = U(x); Z, G, R = torch.tanh(u[..., :3 * w] + W(S)).split(w, -1)
            H = torch.tanh(u[..., 3 * w:] + WH(S * R)); S = (1 - G) * H + Z * S
        return self.out(S).squeeze(-1)


class Jet:
    """rules of differentiation for A = [value | d_tau, grad_z | diag Hess (FADs) | tr(V0 Hess)], along dimension 1"""
    def __init__(self, P, y):
        d = P['d']; self.d = d; self.L = d - 1
        A, B = M.fluxes(y, P); w = (A + B); L = self.L; (self.nr, self.nc) = M.INSTANCES[L]['grid']; n = len(y)
        self.ih = (1 / P['half'])[None, :, None]; self.b = M.birth(y, P)[..., None]; self.w = w[..., None]
        # migration edges split into sea-FAD, horizontal and vertical neighbours (slices instead of gathers)
        ia, ib = P['ia'][L:] - 1, P['ib'][L:] - 1; hor = (ib - ia == 1) & (ia % self.nc != self.nc - 1); wg = w[:, L:]
        self.ws = w[:, :L, None]; self.wh = wg[:, hor][..., None]; self.wv = wg[:, ~hor][..., None]

    def scaled(self, g):                                   # physical gradient (without d_tau) and edge differences
        g = g[:, 1:] * self.ih; B, _, w = g.shape; f = g[:, 1:]; G = f.reshape(B, self.nr, self.nc, w)
        h = (G[:, :, 1:] - G[:, :, :-1]).reshape(B, -1, w); v = f[:, self.nc:] - f[:, :-self.nc] if self.nr > 1 else None
        return g, f - g[:, :1], h, v

    def form(self, p, q):
        r = (self.b * p[0] * q[0]).sum(1, keepdim=True) + (self.ws * p[1] * q[1]).sum(1, keepdim=True) + (self.wh * p[2] * q[2]).sum(1, keepdim=True)
        return r if p[3] is None else r + (self.wv * p[3] * q[3]).sum(1, keepdim=True)

    def cut(self, A):
        d, L = self.d, self.L
        return A[:, :1], A[:, 1:d + 2], A[:, d + 2:d + 2 + L], A[:, -1:]

    def tanh(self, A):
        a, g, h, l = self.cut(A); s = torch.tanh(a); s1 = 1 - s * s; s2 = -2 * s * s1; p = self.scaled(g)
        return torch.cat([s, s1 * g, s1 * h + s2 * g[:, 2:] ** 2, s1 * l + s2 * self.form(p, p)], 1)

    def mul(self, A, B):
        a, ga, ha, la = self.cut(A); b, gb, hb, lb = self.cut(B)
        return torch.cat([a * b, a * gb + b * ga, a * hb + b * ha + 2 * ga[:, 2:] * gb[:, 2:],
                          a * lb + b * la + 2 * self.form(self.scaled(ga), self.scaled(gb))], 1)


class Solver:
    def __init__(self, P, width=50, layers=3, hard=True):
        self.P, self.hard, self.S = P, hard, P['S']
        self.net = DGMNet(P['d'] + 1, width, layers).to(P['cen'].dtype)

    def _x(self, y, t):
        return torch.cat([M.zof(y, self.P), (t / M.T)[..., None]], -1)

    def value(self, y, t):
        t = torch.as_tensor(t, dtype=y.dtype).expand(y.shape[:-1]); x = self._x(y, t); N = self.net(x)
        if self.hard: N = N * (1 - x[..., -1]) * (1 - (x[..., :-1] ** self.P['Q']).sum(-1))
        return self.S * N

    def jets(self, y, t, tape=None):
        """f, d_t f, grad f, diag Hess f (sea entry not computed), tr(V_Y(y,0) Hess f), in physical variables"""
        P = self.P; d, L, Q = P['d'], P['L'], P['Q']; n = self.net; w = n.width; x = self._x(y, t); J = Jet(P, y); B = len(y)
        idx = torch.cat([torch.tensor([d]), torch.arange(d)])

        def rec(kind, name, inp, o):                        # tape for the per-sample gradients (natural gradient)
            if tape is not None: tape.append((kind, name, inp, o))
            return o

        def lin(W, b, name):                                # affine function of the input: constant gradient
            v = x @ W.T + b; g = W.T[idx]
            return rec('x', name, x, torch.cat([v[:, None], g[None].expand(B, -1, -1), x.new_zeros(B, L + 1, W.shape[0])], 1))
        mm = lambda A, W, name: rec('m', name, A, A @ W.T)
        S = J.tanh(lin(n.inp.weight, n.inp.bias, 'inp')); one = x.new_zeros(1, 2 * d + 2, 1); one[0, 0] = 1
        for i, (U, W, WH) in enumerate(zip(n.U, n.W, n.WH)):
            u = lin(U.weight, U.bias, f'U.{i}')
            Z, G, R = J.tanh(u[..., :3 * w] + mm(S, W.weight, f'W.{i}')).split(w, -1)
            H = J.tanh(u[..., 3 * w:] + mm(J.mul(S, R), WH.weight, f'WH.{i}'))
            S = J.mul(one - G, H) + J.mul(Z, S)
        N = mm(S, n.out.weight, 'out'); N = torch.cat([N[:, :1] + n.out.bias, N[:, 1:]], 1)
        if self.hard:
            z, tau = x[:, :-1], x[:, -1:]; F1 = Q * z ** (Q - 1); F2 = Q * (Q - 1) * z ** (Q - 2); q = 1 - (z ** Q).sum(1, keepdim=True)
            g = torch.cat([-q, -(1 - tau) * F1], 1)[..., None]
            lap = (J.b[..., 0] * F2 / P['half'] ** 2).sum(1, keepdim=True)
            lap = lap + (J.w[..., 0] * ((F2 / P['half'] ** 2)[:, P['ia']] + (F2 / P['half'] ** 2)[:, P['ib']])).sum(1, keepdim=True)
            N = J.mul(torch.cat([((1 - tau) * q)[..., None], g, (-(1 - tau) * F2[:, 1:])[..., None], (-(1 - tau) * lap)[..., None]], 1), N)
        a, g, h, l = J.cut(N[..., 0] * self.S)
        hd = torch.cat([h.new_zeros(B, 1), h / P['half'][1:] ** 2], 1)
        return a[:, 0], g[:, 0] / M.T, g[:, 1:] / P['half'], hd, l[:, 0]

    def residual(self, y, t, tape=None):
        P = self.P; f, ft, g, hd, lap = self.jets(y, t, tape); E, k = M.control(y, g, hd, P)
        H = (g * M.drift0(y, P)).sum(-1) + 0.5 * lap + (k * E).sum(-1) - P['gamma'] * (E * E).sum(-1)
        return ft + H, dict(f=f, ft=ft, grad=g, hd=hd, E=E)

    def policy(self, y, t, chunk=2000):
        out = []
        for i in range(0, len(y), chunk):
            yy = y[i:i + chunk]
            with torch.no_grad():
                _, _, g, hd, _ = self.jets(yy, torch.full((len(yy),), float(t), dtype=y.dtype))
            out.append(M.control(yy, g, hd, self.P)[0])
        return torch.cat(out)


class NaturalGradient:
    """Gauss-Newton (natural gradient) step in the sample space with momentum (Kaczmarz/SPRING form): with the scaled
    residual vector r(theta) of the batch and its Jacobian J, phi_k = m phi_{k-1} + J^T (J J^T + lam I)^{-1} (r - m J phi_{k-1}),
    theta <- theta - lr phi_k. It minimizes the same loss |r|^2 as Adam."""
    def __init__(self, sol, lam=1e-6, mom=0.95, clip=0.0):
        self.sol, self.lam, self.mom, self.clip = sol, lam, mom, clip
        self.params = dict(sol.net.named_parameters()); self.n = {k: p.numel() for k, p in self.params.items()}
        self.phi = torch.zeros(sum(self.n.values()), dtype=sol.P['cen'].dtype)

    def rows(self, r, tape):
        """Jacobian of r (one row per sample) with respect to the parameters, from one backward pass"""
        G = torch.autograd.grad(r.sum(), [a[3] for a in tape]); B = len(r); D = {}; dz = self.sol.P['d']
        for (kind, name, inp, _), g in zip(tape, G):
            if kind == 'x':
                W = g[:, 0, :, None] * inp[:, None, :]; gg = g[:, 1:dz + 2].transpose(1, 2)
                W = W + torch.cat([gg[:, :, 1:], gg[:, :, :1]], 2); D[name + '.weight'] = W.reshape(B, -1); D[name + '.bias'] = g[:, 0]
            else:
                D[name + '.weight'] = torch.bmm(g.transpose(1, 2), inp.detach()).reshape(B, -1)
                if name == 'out': D['out.bias'] = g[:, 0]
        return torch.cat([D[k] for k in self.params], 1)

    def step(self, J, r, lr):
        Jd = J.double() if J.numel() < 6e7 else J; K = (Jd @ Jd.T).double(); K.diagonal().add_(self.lam * float(K.diagonal().mean()) + 1e-14)
        rhs = (r - self.mom * (J @ self.phi)).double()
        self.phi = self.mom * self.phi + J.T @ torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(K))[:, 0].to(J.dtype)
        u = lr * self.phi; nu = float(u.norm())
        if self.clip and nu > self.clip: u = u * (self.clip / nu)
        i = 0
        with torch.no_grad():
            for k, p in self.params.items(): p -= u[i:i + self.n[k]].view_as(p); i += self.n[k]


# ---------------------------------------------------------------- sampling
def path_pool(P, N, nt=50, seed=0, spread=0.75, policy=None):
    """states visited by the controlled process, from random starting points and random starting times. Policies:
    thresholds E_i = Emax 1{x_i > theta_i x_i*}, theta_i = (common factor of the path) x (factor of the FAD), or the
    given feedback. In high dimension the common factors matter: independent draws would never give states where all the
    FADs are high, or low, at the same time. No reference solution is used."""
    g = torch.Generator().manual_seed(seed); dt = M.T / nt; ty = P['cen'].dtype; d = P['d']
    Pd = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in P.items()}
    r = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)
    com = spread * (1.6 * r(N, 1) - 0.9); w = r(N, 1)                                  # common and individual displacements
    z = (com * r(N, 1).sqrt() + w * spread * (2 * r(N, d) - 1)).clamp(-spread, spread); z[: N // 5] = 0.15 * (2 * r(N // 5, d) - 1)
    y = Pd['cen'] + Pd['half'] * z; k0 = torch.randint(0, nt, (N,), generator=g); k0[: N // 5] = 0
    th = (0.8 + 1.6 * r(N, 1)) * (0.8 + 0.4 * r(N, P['L'])); ys, ts = [], []
    for n in range(nt):
        on = (k0 <= n) & (M.Fq(y, Pd) < 1); ys.append(y[on]); ts.append((n + r(int(on.sum()))) * dt)
        E = M.EMAX * (y[:, 1:] > th * Pd['xstar']).double() if policy is None else torch.zeros(N, P['L'], dtype=torch.float64)
        if policy is not None: E[on] = policy(y[on].to(ty), n * dt).double()
        y1 = M.em_step(y, E, Pd, dt, g); y = torch.where((on & (M.Fq(y1, Pd) < 1))[:, None], y1, y)
    return torch.cat(ys).to(ty), torch.cat(ts).to(ty)


class Sampler:
    """interior points in O_mu x (0,T): a fraction unif uniform, the others on simulated paths (threshold policies, and
    the current feedback of the network for a fraction onpol of them)"""
    def __init__(self, P, unif, npool, mu=0.0, sol=None, onpol=0.0, nonpol=200, start=0):
        self.P, self.unif, self.npool, self.mu, self.k, self.sol, self.onpol, self.nonpol, self.start = P, unif, npool, mu, 0, sol, onpol, nonpol, start
        self.pool = self.pool2 = None

    def refresh(self, it=0):
        self.k += 1
        if self.unif < 1:
            ins = lambda y, t: (lambda i: (y[i], t[i]))(M.Fq(y, self.P) < (1 - self.mu) ** self.P['Q'])
            self.pool = ins(*path_pool(self.P, self.npool, seed=self.k))
            if self.onpol > 0 and it >= self.start: self.pool2 = ins(*path_pool(self.P, self.nonpol, nt=25, seed=self.k + 500000, policy=self.sol.policy))

    def __call__(self, n):
        P = self.P; ty = P['cen'].dtype; nu = int(round(self.unif * n)); y, t = [], []
        if nu:
            z, _ = M.sample_ball(nu, P['d'], P['Q'], dtype=ty); y.append(P['cen'] + P['half'] * (1 - self.mu) * z); t.append(M.T * torch.rand(nu, dtype=ty))
        m = n - nu; m2 = int(round(self.onpol * m)) if self.pool2 is not None else 0
        for q, c in ((self.pool, m - m2), (self.pool2, m2)):
            if c: i = torch.randint(0, len(q[0]), (c,)); y.append(q[0][i]); t.append(q[1][i])
        return torch.cat(y), torch.cat(t)


def load(path, dtype=torch.float64):
    A = json.load(open(f'{path}/args.json')); P = M.make_params(A['L'], gamma=A['gamma'], cutoff=not A['nocut'], dtype=dtype)
    s = Solver(P, A['width'], A['layers'], bool(A['hard'])); s.net.load_state_dict(torch.load(f'{path}/net.pt')); s.net.to(dtype)
    return s, A


def residuals(sol, y, t, chunk):
    r = []
    with torch.no_grad():
        for i in range(0, len(y), chunk): r.append(sol.residual(y[i:i + chunk], t[i:i + chunk])[0])
    return torch.cat(r)


def main():
    ap = argparse.ArgumentParser()
    A = lambda n, d, **k: ap.add_argument('--' + n, type=type(d), default=d, **k)
    A('L', 2); A('out', ''); A('width', 40); A('layers', 2); A('hard', 1); A('gamma', 5e-4); A('nocut', 0)
    A('opt', 'ng'); A('iters', 1500); A('batch', 512); A('nb', 128); A('lr', 0.1); A('lr_min', 1e-3); A('warmup', 1)
    A('lam', 1e-4); A('mom', 0.9); A('clip', 0.0); A('tail', 1.0, help='fraction of the largest residuals kept (1: L2 loss)'); A('p', 2.0, help='exponent of the L^p loss: residuals weighted by (|e|/max|e|)^(p/2-1)'); A('init', '', help='start from the network of another run')
    A('unif', 0.5, help='fraction of points uniform in Omega, the others on simulated paths'); A('mu', 0.0); A('pool', 4000); A('pool_every', 100)
    A('onpol', 0.4, help='fraction of the path points that follow the current feedback of the network'); A('nonpol', 400); A('onstart', 50)
    A('val_every', 100); A('nval', 4096); A('chunk', 1024); A('seed', 0); A('threads', 0); A('fd', ''); A('dtype', 'float32')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.threads: torch.set_num_threads(a.threads)
    json.dump(vars(a), open(f'{a.out}/args.json', 'w')); ty = getattr(torch, a.dtype); log2 = lambda *x: print(*x, flush=True)
    P = M.make_params(a.L, gamma=a.gamma, cutoff=not a.nocut, dtype=ty); torch.manual_seed(a.seed); d, Q = P['d'], P['Q']
    sol = Solver(P, a.width, a.layers, bool(a.hard)); S = sol.S; npar = sum(p.numel() for p in sol.net.parameters())
    ng = NaturalGradient(sol, a.lam, a.mom, a.clip) if a.opt == 'ng' else None
    adam = torch.optim.Adam(sol.net.parameters(), lr=a.lr) if ng is None else None
    lrf = lambda k: a.lr * k / a.warmup if k < a.warmup else a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * min(1, (k - a.warmup) / max(1, a.iters - a.warmup))))
    smp = Sampler(P, a.unif, a.pool, a.mu, sol, a.onpol, a.nonpol, a.onstart); smp.k = 1000 * a.seed
    st = torch.random.get_rng_state(); torch.manual_seed(12345)                     # fixed validation points
    zu, zb = M.sample_ball(a.nval, d, Q, dtype=ty); yu = P['cen'] + P['half'] * (1 - a.mu) * zu; tu = torch.rand(a.nval, dtype=ty); yb = P['cen'] + P['half'] * zb
    yp, tp = path_pool(P, 2000, seed=987654321, spread=0.5); i = M.Fq(yp, P) < 0.8 ** Q; yp, tp = yp[i], tp[i]; i = torch.randperm(len(yp))[:a.nval]; yp, tp = yp[i], tp[i]; torch.random.set_rng_state(st)
    ref = None
    if a.fd:
        import fdref; ref = fdref.Ref(a.fd); U = {k: torch.as_tensor(ref.value(y.double(), 0.0)) for k, y in (('u', yu), ('p', yp))}
    if a.init: sol.net.load_state_dict(torch.load(f'{a.init}/net.pt'))
    log = dict(S=S, npar=npar, loss=[], val=[]); k0, el = 1, 0.0; ck = f'{a.out}/ckpt.pt'; stop = []
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False); sol.net.load_state_dict(c['net']); log, k0, el, smp.k = c['log'], c['k'] + 1, c['el'], c['pk'] - 1
        torch.random.set_rng_state(c['rng'])
        if ng: ng.phi = c['opt']
        else: adam.load_state_dict(c['opt'])
        log2('resumed at', k0)
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1)); signal.signal(signal.SIGINT, lambda *_: stop.append(1)); t0 = time.time() - el
    smp.refresh(k0 - 1)

    def save(k):
        torch.save(sol.net.state_dict(), f'{a.out}/net.pt'); json.dump(log, open(f'{a.out}/log.json', 'w'))
        c = dict(net=sol.net.state_dict(), opt=ng.phi if ng else adam.state_dict(), log=log, k=k, el=time.time() - t0, pk=smp.k, rng=torch.random.get_rng_state())
        torch.save(c, ck + '.tmp'); os.replace(ck + '.tmp', ck)

    def validate(k):
        eu, ep = residuals(sol, yu, tu, a.chunk), residuals(sol, yp, tp, a.chunk)
        with torch.no_grad():
            v = dict(k=k, time=time.time() - t0, rms=float(eu.pow(2).mean().sqrt()), delta=float(eu.abs().max()), rms_p=float(ep.pow(2).mean().sqrt()),
                     delta_p=float(ep.abs().max()), f0=float(sol.value(P['cen'][None], 0.0)[0]), b=0.0)
            if not a.hard: v['b'] = max(float(sol.value(yu, 1.0).abs().max()), float(sol.value(yb, tu).abs().max()))
            if ref is not None:
                for n, y in (('u', yu), ('p', yp)):
                    D = sol.value(y, 0.0).double() - U[n]; v['sup_' + n] = float(D.abs().max()); v['rel_' + n] = float(D.pow(2).mean().sqrt() / U[n].pow(2).mean().sqrt())
        log['val'].append(v); log2(' '.join(f'{x}={y:.4g}' for x, y in v.items()))
        torch.save(sol.net.state_dict(), f'{a.out}/net_{k:06d}.pt')
    if k0 == 1: log2('parameters', npar, 'S', S); validate(0)
    for k in range(k0, a.iters + 1):
        if k % a.pool_every == 0: smp.refresh(k)
        if a.tail < 1:                                    # tail loss: keep the largest residuals of a larger sample
            y, t = smp(int(round(a.batch / a.tail))); r0 = residuals(sol, y, t, a.chunk).abs(); i = r0.topk(a.batch).indices; y, t, r0 = y[i], t[i], r0[i]; w = (r0 / r0.max()) ** (a.p / 2 - 1)
        else: y, t = smp(a.batch); w = torch.ones(a.batch, dtype=ty)
        mx, rs, Js, tot = 0.0, [], [], 0.0
        if adam: adam.zero_grad()

        def block(r, tape):                               # one micro-block of rows of the scaled residual vector
            if ng: Js.append(ng.rows(r, tape)); rs.append(r.detach())
            else: r.pow(2).sum().backward()
            return float(r.detach().pow(2).sum())
        for i in range(0, a.batch, a.chunk):
            tape = []; e, _ = sol.residual(y[i:i + a.chunk], t[i:i + a.chunk], tape); mx = max(mx, float(e.detach().abs().max())); tot += block(w[i:i + a.chunk] * e * M.T / S / a.batch ** 0.5, tape)
        if not a.hard:
            z, zz = M.sample_ball(a.nb, d, Q, dtype=ty); Y = torch.cat([P['cen'] + P['half'] * z, P['cen'] + P['half'] * zz])
            tape = []; f = sol.jets(Y, torch.cat([torch.full((a.nb,), M.T, dtype=ty), M.T * torch.rand(a.nb, dtype=ty)]), tape)[0]; tot += block(f / S / a.nb ** 0.5, tape)
        if ng: ng.step(torch.cat(Js), torch.cat(rs), lrf(k))
        else:
            nn.utils.clip_grad_norm_(sol.net.parameters(), a.clip or 1.0)
            for g in adam.param_groups: g['lr'] = lrf(k)
            adam.step()
        log['loss'].append((k, time.time() - t0, tot, mx))
        if k % a.val_every == 0 or k == a.iters or (a.fd and k in (2, 5, 10, 15, 20, 30, 40, 50, 70)): validate(k); save(k)
        if stop: save(k); sys.exit(130)
    log['done'] = True; save(a.iters)


if __name__ == '__main__':
    main()
