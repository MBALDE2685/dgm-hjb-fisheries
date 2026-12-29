"""Figures (PDF + PNG), tables (tex) and summary of the key numbers, from the files of a results directory.
  python figures.py --results ../results_full
A figure whose data are missing is skipped."""
import argparse, glob, json, os, sys, traceback
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
ap = argparse.ArgumentParser(); ap.add_argument('--results', default='../results_full'); a = ap.parse_args(); R = os.path.abspath(a.results)
for d in ('figures', 'tables'): os.makedirs(f'{R}/{d}', exist_ok=True)
BL, OR, AQ, YE, MA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'; INK, INK2, GR = '#191919', '#666666', '#e7e7e7'
SEQ = LinearSegmentedColormap.from_list('b', ['#eaf3fe', '#84b9f3', '#338ced', '#1757ac', '#0b2f63'])
T3 = ['#84b9f3', '#338ced', '#1757ac', '#0b2f63']                       # ordered times: one hue, light to dark
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GR, 'grid.linewidth': .6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.8, 'savefig.bbox': 'tight', 'savefig.dpi': 170, 'figure.constrained_layout.use': True})
TO = M.UNIT; js = lambda f: json.load(open(f'{R}/{f}')); FIGS, SUM = [], {}
arr = lambda x: np.array(x, float)
NAMES = dict(dgm='DGM, $L^2$ loss', inf='DGM, $L^\\infty$ loss', fd='finite differences', decoupled='decoupled (1D HJB)', threshold='threshold', myopic='myopic', constant='constant effort', max='maximal effort')
from matplotlib.ticker import NullFormatter, LogLocator
plain = lambda *axs: [(b.set_minor_formatter(NullFormatter())) for x in axs for b in (x.xaxis, x.yaxis)]
letters = lambda axs, x=0.0: [ax.set_title(f'({c}) ' + ax.get_title(loc='left'), loc='left') for c, ax in zip('abcdefghi', np.ravel(axs))]


def mcf(L):
    r = js(f'mc/L{L}.json'); f = f'{R}/mc/L{L}_tail.json'
    if os.path.exists(f): q = json.load(open(f)); r['policies']['inf'] = q['policies']['dgm']; r['f0_inf'] = q['f0']
    return r
def fig(name):
    def dec(f):
        FIGS.append((name, f)); return f
    return dec
def save(F, name):
    F.savefig(f'{R}/figures/{name}.pdf'); F.savefig(f'{R}/figures/{name}.png'); plt.close(F)
def surf(ax, X, T, Z, zl, xl):
    ax.plot_surface(X, T, Z, cmap=SEQ, linewidth=0, antialiased=True, rcount=80, ccount=80); ax.set_xlabel(xl, labelpad=1); ax.set_ylabel('$t$ (years)', labelpad=1); ax.set_title(zl, loc='left')
    ax.view_init(24, -128); ax.tick_params(pad=0, labelsize=7); [p.set_facecolor('white') for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane)]; ax.locator_params(nbins=5)


LOSS = {'': '$L^2$ loss', '_tail': '$L^\\infty$ loss'}; SUF = {'': '', '_tail': '_Linf'}
def value2(n=''):
    p = js(f'post/L2{n}.json'); s = p['sections']['1']; x, t = arr(s['x']) * TO, arr(s['t']); f, U = arr(s['f']), arr(s['U']); X, TT = np.meshgrid(x, t)
    F = plt.figure(figsize=(7.2, 5.2)); a1 = F.add_subplot(231, projection='3d'); surf(a1, X, TT, f, 'DGM $f$ (k\\$)', '$x_1$ (t)')
    a2 = F.add_subplot(232, projection='3d'); surf(a2, X, TT, U, 'finite diff. $U$ (k\\$)', '$x_1$ (t)')
    a3 = F.add_subplot(233); m = a3.pcolormesh(x, t, f - U, cmap=LinearSegmentedColormap.from_list('d', [BL, '#efefef', OR]), vmin=-abs(f - U).max(), vmax=abs(f - U).max(), shading='gouraud', rasterized=True); F.colorbar(m, ax=a3); a3.grid(False); a3.set_title('$f-U$ (k\\$)', loc='left'); a3.set(xlabel='$x_1$ (t)', ylabel='$t$ (years)')
    A = [F.add_subplot(2, 3, k) for k in (4, 5, 6)]
    for ax, i, nx in ((A[0], '1', '$x_1$'), (A[1], '0', '$x_s$')):
        s = p['sections'][i]; x = arr(s['x']) * TO
        for c, k in zip(T3[::-1], (0, 10, 20, 30)):
            ax.plot(x, s['f'][k], color=c, label=f"$t={s['t'][k]:g}$"); ax.plot(x[4::10], s['U'][k][4::10], 'o', ms=3, mfc='white', mec=c, mew=.9)
        ax.set(xlabel=nx + ' (t)'); ax.set_title(f'value against {nx} (k\\$)', loc='left'); ax.set_ylim(0, None)
    A[0].legend(loc='upper left', handlelength=1.2)
    s = p['sections']['1']; x = arr(s['x'])
    for c, v in zip(T3, (.25, .5, .75)):
        j = np.argmin(abs(x - v * s['K'])); A[2].plot(t, arr(s['f'])[:, j], color=c, label=f'$x_1={v:g}\\,K_1$'); A[2].plot(t[::4], arr(s['U'])[::4, j], 'o', ms=3, mfc='white', mec=c, mew=.9)
    A[2].legend(handlelength=1.2); A[2].set(xlabel='$t$ (years)'); A[2].set_title('value against time (k\\$)', loc='left'); letters([a1, a2, a3] + A); F.suptitle(f'$L=2$, {LOSS[n]}', fontsize=9, color=INK2); save(F, 'L2_value' + SUF[n])
@fig('L2_value')
def _(): value2()
@fig('L2_value_Linf')
def _(): value2('_tail')


def control2(n=''):
    p = js(f'post/L2{n}.json'); F, A = plt.subplots(2, 3, figsize=(7.2, 4.3)); s = p['sections']['1']; x, t = arr(s['x']) * TO, arr(s['t'])
    for ax, k, nm in ((A[0, 0], 'E', 'DGM'), (A[0, 1], 'UE', 'finite differences')):
        m = ax.pcolormesh(x, t, arr(s[k]), cmap=SEQ, vmin=0, vmax=50, rasterized=True); ax.grid(False); ax.set_title(f'$E_1^*(x_1,t)$, {nm}', loc='left'); ax.axvline(s['xstar'] * TO, color=INK, lw=1, ls=':'); ax.set(xlabel='$x_1$ (t)', ylabel='$t$ (years)')
    F.colorbar(m, ax=A[0, 1])
    for c, k in zip(T3[::-1], (0, 10, 20, 30)):
        A[0, 2].plot(x, s['E'][k], color=c, label=f"$t={s['t'][k]:g}$"); A[0, 2].plot(x[::4], s['UE'][k][::4], 'o', ms=2.6, mfc='white', mec=c, mew=.8)
    A[0, 2].legend(handlelength=1.2); A[0, 2].set(xlabel='$x_1$ (t)'); A[0, 2].set_title('slices of $E_1^*$', loc='left')
    q = p['maps']; x1, x2 = arr(q['x1']) * TO, arr(q['x2']) * TO
    for ax, tt, k, nm in ((A[1, 0], '0.0', 'E1', '$E_1^*$, $t=0$'), (A[1, 1], '0.0', 'E2', '$E_2^*$, $t=0$'), (A[1, 2], '0.75', 'E1', '$E_1^*$, $t=0.75$')):
        m = ax.pcolormesh(x1, x2, arr(q[tt][k]).T, cmap=SEQ, vmin=0, vmax=50, rasterized=True); ax.contour(x1, x2, arr(q[tt]['U' + k]).T, [25], colors=OR, linewidths=1.4); ax.grid(False); ax.set(xlabel='$x_1$ (t)', ylabel='$x_2$ (t)'); ax.set_title(nm + ' (DGM)', loc='left')
    F.colorbar(m, ax=A[1, 2]); letters(A); F.suptitle(f'$L=2$, {LOSS[n]}', fontsize=9, color=INK2); save(F, 'L2_control' + SUF[n])
@fig('L2_control')
def _(): control2()
@fig('L2_control_Linf')
def _(): control2('_tail')


def traj(L, sel, nn=''):
    r = js(f'mc/L{L}.json'); r['policies']['dgm'] = js(f'mc/L{L}{nn}.json')['policies']['dgm']; P = M.make_params(L); P0 = r['policies']['dgm']['ts']; t = arr(P0['t']); n = len(sel); ns = len(sel) + 2
    F, A = plt.subplots(2, 3, figsize=(7.2, 4.1)); A = A.ravel(); K = P['Kall'].numpy() * TO
    band = lambda ax, q: (ax.fill_between(t, q[:, 0], q[:, 4], color=BL, alpha=.15, lw=0, label='5–95%'), ax.fill_between(t, q[:, 1], q[:, 3], color=BL, alpha=.28, lw=0, label='25–75%'), ax.plot(t, q[:, 2], color=BL, label='median'))
    band(A[0], arr(P0['xs']) * TO); A[0].set_title('open sea $x_s$ (t)', loc='left'); A[0].legend(handlelength=1.4)
    for ax, i in zip(A[1:3], sel):
        band(ax, arr(P0['x'])[:, i - 1] * TO); ax.axhline(float(P['xstar'][i - 1]) * TO, color=INK2, lw=1, ls=':'); ax.set_title(f'FAD {i}, $x_{{{i}}}$ (t); dotted: $x_{{{i}}}^*$', loc='left')
        ax.plot(t, arr(P0['paths'])[:, 0, i] * TO, color=INK, lw=.7)
    if L == 2:
        for i, c in ((1, BL), (2, OR)):
            A[3].plot(t, arr(P0['E'])[:, i - 1], color=c, label=f'$E_{i}$, DGM')
            if 'fd' in r['policies']: A[3].plot(t[::5], arr(r['policies']['fd']['ts']['E'])[::5, i - 1], 'o', ms=3, mfc='white', mec=c, mew=.9, label=f'$E_{i}$, FD')
        A[3].legend(ncol=2, handlelength=1.2, columnspacing=.8)
    else:
        q = arr(P0['Etot']); A[3].fill_between(t, q[:, 0], q[:, 4], color=BL, alpha=.15, lw=0); A[3].plot(t, q[:, 5], color=BL)
    A[3].set_title('mean optimal effort' + ('' if L == 2 else ' per FAD'), loc='left'); A[3].set_ylim(0, 50)
    for k, c in (('dgm', BL), ('threshold', OR), ('myopic', AQ)):
        if k in r['policies']: A[4].plot(t, arr(r['policies'][k]['ts']['J'])[:, 5], color=c, label='DGM' if k == 'dgm' else NAMES[k])
    A[4].legend(handlelength=1.4); A[4].set_title('mean cumulative profit (k\\$)', loc='left')
    for k, c in (('dgm', BL), ('threshold', OR), ('myopic', AQ)):
        if k in r['policies']: A[5].plot(t, arr(r['policies'][k]['ts']['xtot'])[:, 2] * TO, color=c, label=NAMES[k])
    A[5].set_title('median biomass per FAD (t)', loc='left'); [ax.set_xlabel('$t$ (years)') for ax in A[3:]]; letters(A); F.suptitle(f'$L={L}$, {LOSS[nn]}', fontsize=9, color=INK2); save(F, f'L{L}_trajectories' + SUF[nn])
@fig('L2_traj')
def _(): traj(2, (1, 2))
@fig('L9_traj')
def _(): traj(9, (1, 5))
@fig('L99_traj')
def _(): traj(99, (1, 5))


def large(L, nn=''):
    p = js(f'post/L{L}{nn}.json'); s = p['collective']; fr, t = arr(s['frac']), arr(s['t']); k = ~np.isnan(arr(s['f'])[0]); f, E = arr(s['f'])[:, k], arr(s['E'])[:, k]; x = fr[k]; X, TT = np.meshgrid(x, t)
    F = plt.figure(figsize=(7.2, 4.6)); A = [F.add_subplot(231, projection='3d')] + [F.add_subplot(2, 3, i) for i in range(2, 7)]; surf(A[0], X, TT, f, 'value $f$ (k\\$)', 'filling $x_i/K_i$')
    for c, j in zip(T3[::-1], (0, 10, 20, 30)): A[1].plot(x, f[j], color=c, label=f'$t={t[j]:g}$'); A[4].plot(x, E[j], color=c)
    A[1].legend(handlelength=1.2); A[1].set(xlabel='filling $x_i/K_i$, all $i$'); A[1].set_title('value against biomass', loc='left')
    for c, v in zip(T3, (.25, .5, .75)): A[2].plot(t, f[:, np.argmin(abs(x - v))], color=c, label=f'$x_i={v:g}\\,K_i$')
    A[2].legend(handlelength=1.2, loc='upper right'); A[2].set_ylim(0, 1.3 * np.nanmax(f[0, np.abs(x - .75) < .01])); A[2].set(xlabel='$t$ (years)'); A[2].set_title('value against time', loc='left')
    m = A[3].pcolormesh(x, t, E, cmap=SEQ, vmin=0, vmax=50, rasterized=True); F.colorbar(m, ax=A[3]); A[3].grid(False); A[3].set(xlabel='filling $x_i/K_i$, all $i$', ylabel='$t$ (years)'); A[3].set_title('mean effort', loc='left')
    A[4].set(xlabel='filling $x_i/K_i$, all $i$'); A[4].set_title('slices of the mean effort', loc='left'); s = p['sections']['1']; x = arr(s['x']) * TO
    for c, j in zip(T3[::-1], (0, 10, 20, 30)): A[5].plot(x, s['E'][j], color=c)
    A[5].axvline(s['xstar'] * TO, color=INK2, lw=1, ls=':'); A[5].set(xlabel='$x_1$ (t)'); A[5].set_title('slices of $E_1^*$', loc='left'); letters(A); F.suptitle(f'$L={L}$, {LOSS[nn]}', fontsize=9, color=INK2); save(F, f'L{L}_value_control' + SUF[nn])
@fig('L9_large')
def _(): large(9)
@fig('L99_large')
def _(): large(99)


for _L, _s in ((2, (1, 2)), (9, (1, 5)), (99, (1, 5))): FIGS.append((f'L{_L}_traj_Linf', lambda L=_L, s=_s: traj(L, s, '_tail')))
for _L in (9, 99): FIGS.append((f'L{_L}_large_Linf', lambda L=_L: large(L, '_tail')))


@fig('losses_L2')
def _():
    """L2 loss, L-infinity loss and plain maximum: same domain O_0.1, same iterations"""
    N = (('L2_mu', BL, '$L^2$ loss'), ('L2_tail', OR, '$L^\\infty$ loss'), ('L2_max', AQ, 'plain maximum')); D = {n: js(f'post/{n}.json') for n, _, _ in N}; G = {n: js(f'runs/{n}/log.json') for n, _, _ in N}
    F, A = plt.subplots(2, 3, figsize=(7.2, 4.5)); A = A.ravel()
    for n, c, l in N:
        s = D[n]['sections']['1']; x = arr(s['x']) * TO; A[0].plot(x, s['f'][0], color=c, label=l); A[1].plot(x, s['E'][0], color=c)
        v = G[n]['val'][1:]; A[2].loglog([q['k'] for q in v], [100 * q['rel_p'] for q in v], color=c); A[3].loglog([q['k'] for q in v], [q['delta'] for q in v], color=c); A[4].loglog([q['k'] for q in v], [q['rms_p'] for q in v], color=c)
        q = [q for q in D[n]['levels'] if q['mu'] >= .1]; A[5].semilogy([z['mu'] for z in q], [z['delta'] for z in q], 'o-', ms=4, color=c)
    A[0].plot(x[::6], s['U'][0][::6], 'o', ms=3, mfc='white', mec=INK, mew=.8, label='finite diff.'); A[1].plot(x[::6], s['UE'][0][::6], 'o', ms=3, mfc='white', mec=INK, mew=.8)
    F.legend(*A[0].get_legend_handles_labels(), loc='outside upper center', ncol=4)
    for ax, xl, tt in zip(A, ('$x_1$ (t)', '$x_1$ (t)', 'iteration', 'iteration', 'iteration', '$\\mu$'), ('value at $t=0$ (k\\$)', 'effort $E_1^*$ at $t=0$', 'relative $L^2$ error (%)', 'max residual, $O_{0.1}$ (k\\$/yr)', 'rms residual, visited (k\\$/yr)', 'max residual on $O_\\mu$ (k\\$/yr)')): ax.set_xlabel(xl); ax.set_title(tt, loc='left')
    plain(*A[2:]); letters(A); save(F, 'losses_L2')


def losses(L):
    N = (('', BL, '$L^2$ loss'), ('_tail', OR, '$L^\\infty$ loss')); F, A = plt.subplots(1, 4, figsize=(7.2, 2.2)); D = {n: js(f'post/L{L}{n}.json') for n, _, _ in N}
    for n, c, l in N:
        s = D[n]['collective']; fr = arr(s['frac']); k = (fr > .2) & (fr < .8); A[0].plot(fr[k], arr(s['f'])[0, k], color=c, label=l); A[1].plot(fr[k], arr(s['E'])[0, k], color=c)
        v = js(f'runs/L{L}{n}/log.json')['val'][1:]; A[2].semilogy([q['k'] for q in v], [q['rms_p'] for q in v], 'o-', ms=3, color=c); A[3].semilogy([q['k'] for q in v], [q['delta_p'] for q in v], 'o-', ms=3, color=c)
    F.legend(*A[0].get_legend_handles_labels(), loc='outside upper center', ncol=2)
    for ax, xl, tt in zip(A, ('filling $x_i/K_i$',) * 2 + ('iteration',) * 2, ('value, $t=0$ (k\\$)', 'mean effort, $t=0$', 'rms residual', 'max residual')): ax.set_xlabel(xl); ax.set_title(tt, loc='left')
    plain(*A[2:]); letters(A); save(F, f'losses_L{L}')
for _L in (9, 99): FIGS.append((f'losses_L{_L}', lambda L=_L: losses(L)))


@fig('policies')
def _():
    Ls = [L for L in (2, 9, 99) if os.path.exists(f'{R}/mc/L{L}.json')]
    if not Ls: raise FileNotFoundError(2, 'no Monte Carlo file', f'{R}/mc')
    F, A = plt.subplots(1, len(Ls), figsize=(7.2, 2.5), sharey=True, squeeze=False); A = A[0]; order = ['max', 'constant', 'myopic', 'threshold', 'decoupled', 'inf', 'dgm', 'fd']
    for ax, L in zip(A, Ls):
        r = mcf(L); b = r['policies']['dgm']['J']; ax.axvline(100, color='#c2c2c2', lw=1); ax.axvline(100 * r['f0'] / b, color=INK2, lw=1, ls='--')
        for i, k in enumerate(order):
            if k not in r['policies']: continue
            v = r['policies'][k]; x = 100 * v['J'] / b; e = 100 * v['ci'] / b; lo = 40
            if x < lo: ax.text(lo + 1, i, f"◂ {x:.0f}%", va='center', fontsize=7, color=INK2); continue
            ax.errorbar(x, i, xerr=e, fmt='o', ms=6, color=BL if k == 'dgm' else OR if k == 'inf' else '#9c9c9c', lw=1.4)
            ax.text(x - 3 - e, i, f'{x:.1f}', va='center', ha='right', fontsize=7, color=INK2)
        ax.set_yticks(range(len(order)), [NAMES[k] for k in order]); ax.set_xlim(40, 112); ax.set_ylim(-.6, len(order) - .4); ax.set_title(f'$L={L}$', loc='left'); ax.set_xlabel('mean profit (% of DGM policy)')
    letters(A); save(F, 'policies')


@fig('convergence')
def _():
    p = js('post/L2.json'); F, A = plt.subplots(2, 3, figsize=(7.2, 4.3)); A = A.ravel()
    for n, c, l in (('L2', BL, 'natural gradient'), ('L2_adam', OR, 'Adam')):
        if not os.path.exists(f'{R}/runs/{n}/log.json'): continue
        g = js(f'runs/{n}/log.json'); l0 = arr(g['loss']); w = 10 if n == 'L2' else 100; m = len(l0) // w * w; A[0].loglog(l0[:m, 1].reshape(-1, w).mean(1), l0[:m, 2].reshape(-1, w).mean(1), color=c, label=l)
        v = g['val'][1:]; A[1].loglog([q['time'] for q in v], [100 * q['rel_p'] for q in v], color=c, label=l)
    A[0].legend(); A[0].set(xlabel='time (s)'); A[0].set_title('loss $\\mathcal{J}_2/S^2$', loc='left'); A[1].set(xlabel='time (s)'); A[1].set_title('relative $L^2$ error at $t=0$ (%)', loc='left')
    v = [q for q in p['snap'] if q['k'] > 0]; A[2].loglog([q['b'] + q['delta'] for q in v], [q['sup'] for q in v], 'o', color=BL, ms=4); lim = [min(q['sup'] for q in v) * .6, max(q['b'] + q['delta'] for q in v) * 1.6]
    A[2].plot(lim, lim, color=INK2, lw=1, ls='--'); A[2].set(xlabel='bound $B+T\\delta_O$ (k\\$)', ylabel='$\\sup_O|f-U|$ (k\\$)'); A[2].set_title('error under the bound', loc='left')
    A[3].loglog([q['rms'] for q in v], [q['sup'] for q in v], 'o', color=BL, ms=4); A[3].set(xlabel='$L^2$ residual on $O_{0.2}$ (k\\$/yr)'); A[3].set_title('$\\sup_O|f-U|$ (k\\$)', loc='left')
    l = [q for q in p['levels'] if q['mu'] > 0]; mu = [q['mu'] for q in l]; A[4].semilogy(mu, [q['bound'] for q in l], 'o--', color=INK2, ms=4, label='bound'); A[4].semilogy(mu, [q['sup'] for q in l], 'o-', color=BL, ms=4, label='error'); A[4].legend(); A[4].set(xlabel='$\\mu$'); A[4].set_title('interior estimates on $O_\\mu$ (k\\$)', loc='left')
    W = [(w, js(f'runs/L2_w{w}/log.json')['val'][-1]) for w in (4, 8, 16, 32, 64) if os.path.exists(f'{R}/runs/L2_w{w}/log.json')]
    A[5].loglog([w for w, _ in W], [100 * q['rel_p'] for _, q in W], 'o-', color=BL, ms=4, label='error (%)'); A[5].set_xticks([w for w, _ in W], [str(w) for w, _ in W]); A[5].minorticks_off(); A[5].set(xlabel='width $M$'); A[5].set_title('relative $L^2$ error (%)', loc='left'); plain(*A[:5]); letters(A); save(F, 'convergence')


@fig('regularization')
def _():
    import fdref; h = '0.5' if os.path.exists(f'{R}/fd/fd_g0_h0.5.npy') else '1.0'; U0 = np.load(f'{R}/fd/fd_g0_h{h}.npy', allow_pickle=True).item()['U']; rows = []
    for g, n in ((1e-4, 'g0.0001'), (2e-4, 'g0.0002'), (5e-4, 'ref'), (1e-3, 'g0.001'), (2e-3, 'g0.002')):
        D = U0 - np.load(f'{R}/fd/fd_{n}_h{h}.npy', allow_pickle=True).item()['U']; rows.append((g, D.max(), D.min(), g * 2 * M.EMAX**2))
    r = arr(rows); F, A = plt.subplots(1, 2, figsize=(5.6, 2.3)); A[0].loglog(r[:, 0], r[:, 3], '--', color=INK2, label='bound $\\gamma_ELE_{\\max}^2T$'); A[0].loglog(r[:, 0], r[:, 1], 'o-', color=BL, ms=4, label='$\\sup(U_0-U_\\gamma)$'); A[0].legend(); A[0].set(xlabel='$\\gamma_E$'); A[0].set_title('regularization error (k\\$)', loc='left')
    H = []
    for f in sorted(glob.glob(f'{R}/fd/fd_ref_h*.json')): H.append(json.load(open(f)))
    H.sort(key=lambda q: -q['h']); u = arr([q['U0'] for q in H]); hh = arr([q['h'] for q in H]); ex = u[-1] + (u[-1] - u[-2]) / 3; A[1].loglog(hh, abs(u - ex), 'o-', color=BL, ms=4); A[1].loglog(hh, abs(u[0] - ex) * (hh / hh[0])**2, '--', color=INK2, label='slope 2'); A[1].legend(); A[1].set(xlabel='grid step $h$ (units)'); A[1].set_title('FD error at $(\\mathbf{y}_0,0)$ (k\\$)', loc='left')
    A[1].set_xticks(hh, [f'{q:g}' for q in hh]); A[1].minorticks_off(); letters(A); save(F, 'regularization'); SUM['regularization'] = rows; SUM['fd'] = H


def tables():
    P = {L: mcf(L) for L in (2, 9, 99) if os.path.exists(f'{R}/mc/L{L}.json')}; SUM['policies'] = {L: {k: (v['J'], v['ci'], v['inside'], v['ts']['zmax_q'][3]) for k, v in r['policies'].items()} | {'f0': r['f0'], 'f0_inf': r.get('f0_inf'), 'U0': r.get('U0')} for L, r in P.items()}
    o = '\\begin{tabular}{|l|' + 'c|c|' * len(P) + '}\n\\hline\n & ' + ' & '.join(f'\\multicolumn{{2}}{{c|}}{{$L={L}$}}' for L in P) + ' \\\\\npolicy' + ' & mean profit & in $\\Omega$' * len(P) + ' \\\\\n\\hline\n'
    for k in ('fd', 'dgm', 'inf', 'decoupled', 'threshold', 'myopic', 'constant', 'max'): o += NAMES[k] + ''.join(f" & ${r['policies'][k]['J']:.1f} \\pm {r['policies'][k]['ci']:.1f}$ & {100 * r['policies'][k]['inside']:.1f}\\%" if k in r['policies'] else ' & -- & --' for r in P.values()) + ' \\\\\n'
    open(f'{R}/tables/policies.tex', 'w').write(o + '\\hline\nvalue $f(\\mathbf y_0,0)$' + ''.join(f" & {r['f0']:.1f} & " for r in P.values()) + ' \\\\\n\\hline\n\\end{tabular}\n')
    o = '\\begin{tabular}{|l|c|c|c|c|c|c|}\n\\hline\nrun & parameters & time (s) & $f(\\mathbf y_0,0)$ & rms residual & sup residual & rel.\\ error (\\%) \\\\\n\\hline\n'; SUM['runs'] = {}
    for f in sorted(glob.glob(f'{R}/runs/*/log.json')):
        g = json.load(open(f)); v = g['val'][-1]; n = f.split('/')[-2]; SUM['runs'][n] = dict(npar=g['npar'], **v); rel = f"{100 * v['rel_p']:.2f}" if 'rel_p' in v else '--'
        o += f"{n.replace('_', chr(92) + '_')} & {g['npar']} & {v['time']:.0f} & {v['f0']:.2f} & {v['rms_p']:.3g} & {v['delta_p']:.3g} & {rel} \\\\\n"
    open(f'{R}/tables/runs.tex', 'w').write(o + '\\hline\n\\end{tabular}\n')


for n, f in FIGS:
    try: f(); print('ok     ', n)
    except FileNotFoundError as e: print('skipped', n, e.filename)
    except Exception: print('ERROR  ', n); traceback.print_exc()
tables(); json.dump(SUM, open(f'{R}/summary.json', 'w'), indent=1, default=float)
