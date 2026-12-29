#!/usr/bin/env python3
"""Runs all the numerical experiments of Section 5 on a CPU machine. Finished tasks are skipped, interrupted trainings
resume from their last checkpoint.
  python run.py                      everything (config full)      python run.py --config quick   short budgets
  python run.py --list               plan and state                python run.py --only 'L2|figures'
  python run.py --cores 16           cores to use (default: all)   python run.py --retry         forget the failures
"""
import argparse, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, 'src')


def tasks(cfg, R):
    """name -> (command, dependencies, threads)"""
    q = cfg == 'quick'; T = {}; fd = f'{R}/fd'; h0 = 0.25; ref = f'{fd}/fd_ref_h{h0}.npy'
    def add(n, cmd, deps=(), th=1): T[n] = (cmd, list(deps), th)
    # ---- finite differences (L = 2)
    for h in (2.0, 1.0, 0.5, 0.25): add(f'fd_ref_h{h}', f'fdref.py --name ref --h {h} --out {fd}', th=4 if h < 1 else 1)
    for g in (0.0, 1e-4, 2e-4, 1e-3, 2e-3): add(f'fd_g{g:g}', f'fdref.py --name g{g:g} --h 0.5 --gamma {g:g} --out {fd}', th=2)
    add('fd_g0_fine', f'fdref.py --name g0 --h {h0} --gamma 0 --out {fd}', th=4)
    add('fd_nocut', f'fdref.py --name nocut --nocut 1 --h {h0} --out {fd}', th=4)
    # ---- trainings: L = 2
    it = 300 if q else 1500; R2 = [f'fd_ref_h{h0}']
    def tr(n, L, a, deps=(), th=2): add('train_' + n, f'dgm.py --L {L} --out {R}/runs/{n} {a}', deps, th)
    b2 = f'--iters {it} --fd {ref}'; tr('L2', 2, b2 + f' --batch 1024 --val_every {25 if q else 50}', R2, 4)
    for s in (1, 2, 3, 4): tr(f'L2_s{s}', 2, f'{b2} --seed {s}', R2)
    for w in (4, 8, 16, 32, 64): tr(f'L2_w{w}', 2, f'{b2} --width {w}', R2)
    
    # L2 loss, L-infinity loss (mean of the 10% largest squared residuals) and plain maximum, on O_0.1, same settings
    bi = b2 + f' --mu 0.1 --batch 512 --val_every {25 if q else 50}'; tr('L2_mu', 2, bi, R2); tr('L2_tail', 2, bi + ' --tail 0.1', R2)
    tr('L2_max', 2, bi + f' --batch 1 --tail 0.0002', R2); tr('L2_maxadam', 2, bi + f' --batch 1 --tail 0.0002 --opt adam --lr 1e-3 --lr_min 1e-5 --warmup 200 --iters {it * 10} --val_every {it}', R2)
    tr('L2_soft', 2, b2 + ' --hard 0', R2)
    tr('L2_adam', 2, f'--opt adam --lr 1e-3 --lr_min 1e-5 --warmup 200 --iters {it * 10} --val_every {it} --fd {ref}', R2)
    bz = f'--iters {it} --mu 0.1 --batch 512 --val_every {25 if q else 50}'
    tr('L2_g0', 2, f'{bz} --gamma 0 --fd {fd}/fd_g0_h{h0}.npy', ['fd_g0_fine']); tr('L2_nocut', 2, f'{bz} --nocut 1 --fd {fd}/fd_nocut_h{h0}.npy', ['fd_nocut'])
    for n, dep in (('g0', 'fd_g0_fine'), ('nocut', 'fd_nocut')): add('post_L2_' + n, f'post.py --net {R}/runs/L2_{n} --fd {fd}/fd_{n}_h{h0}.npy --out {R}/post/L2_{n}.json', ['train_L2_' + n, dep], 2)
    # ---- L = 9, 99: interior loss, points on simulated paths
    tr('L9', 9, f'--width 64 --layers 2 --unif 0 --mu 0.15 --chunk 256 --batch {512 if q else 1024} --iters {300 if q else 2000} --pool_every 50 --val_every {25 if q else 50}', th=4)
    tr('L9_tail', 9, f'--width 64 --layers 2 --unif 0 --mu 0.15 --chunk 256 --batch {512 if q else 1024} --tail 0.1 --iters {300 if q else 2000} --pool_every 50 --val_every {25 if q else 50}', th=4)
    for s in () if q else (1, 2): tr(f'L9_s{s}', 9, f'--width 64 --layers 2 --unif 0 --mu 0.15 --chunk 256 --batch 1024 --iters 2000 --pool_every 50 --seed {s}', th=4)
    tr('L99', 99, f'--width 128 --layers 1 --unif 0 --mu 0.15 --chunk 64 --batch {640 if q else 1536} --iters {600 if q else 3000} --lam 1e-3 --lr 0.2 --lr_min {0.01 if q else 0.005} --pool 1000 --pool_every 10 --nonpol {100 if q else 200} --nval 512 --val_every 25', th=12)
    tr('L99_tail', 99, f'--width 128 --layers 1 --unif 0 --mu 0.15 --chunk 64 --batch {384 if q else 1024} --tail 0.1 --iters {600 if q else 3000} --lam 1e-3 --lr 0.2 --lr_min {0.01 if q else 0.005} --pool 1000 --pool_every 10 --nonpol {100 if q else 200} --nval 512 --val_every 25', th=12)
    # ---- post-processing and Monte Carlo
    for n in ('L2', 'L2_tail', 'L2_max', 'L2_mu', 'L2_soft', 'L2_adam'): add('post_' + n, f'post.py --net {R}/runs/{n} --fd {ref} --out {R}/post/{n}.json', ['train_' + n] + R2, 2)
    for n in ('L9', 'L9_tail', 'L99', 'L99_tail'): add('post_' + n, f'post.py --net {R}/runs/{n} --out {R}/post/{n}.json', ['train_' + n], 2)
    N = 1 if q else 5
    add('constants', f'constants.py --out {R}/constants.json')
    for n in ('L2', 'L2_mu', 'L2_tail', 'L9', 'L9_tail', 'L99', 'L99_tail'): add('paths_' + n, f'paths.py --net {R}/runs/{n} --N {(200 if "L99" in n else 1000) * N} --out {R}/paths/{n}.json', ['train_' + n], 2)
    add('mc_L2', f'mc.py --L 2 --net {R}/runs/L2 --fd {ref} --N {4000 * N} --nt 400 --out {R}/mc/L2.json', ['train_L2'] + R2, 2)
    add('mc_L9', f'mc.py --L 9 --net {R}/runs/L9 --N {2000 * N} --out {R}/mc/L9.json', ['train_L9'], 2)
    add('mc_L99', f'mc.py --L 99 --net {R}/runs/L99 --N {400 * N} --nt 100 --out {R}/mc/L99.json', ['train_L99'], 4)
    add('mc_L2_tail', f'mc.py --L 2 --net {R}/runs/L2_tail --heur 0 --N {4000 * N} --nt 400 --out {R}/mc/L2_tail.json', ['train_L2_tail'], 2)
    add('mc_L9_tail', f'mc.py --L 9 --net {R}/runs/L9_tail --heur 0 --N {2000 * N} --out {R}/mc/L9_tail.json', ['train_L9_tail'], 2)
    add('mc_L99_tail', f'mc.py --L 99 --net {R}/runs/L99_tail --heur 0 --N {400 * N} --nt 100 --out {R}/mc/L99_tail.json', ['train_L99_tail'], 4)
    add('figures', f'figures.py --results {R}', [n for n in T if n.startswith(('constants', 'paths_', 'post_', 'mc_', 'fd_', 'train_'))]); return T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', default='full'); ap.add_argument('--results', default=''); ap.add_argument('--only', default='')
    ap.add_argument('--cores', type=int, default=os.cpu_count()); ap.add_argument('--list', action='store_true'); ap.add_argument('--retry', action='store_true'); a = ap.parse_args()
    R = os.path.abspath(a.results or os.path.join(HERE, 'results_' + a.config)); T = tasks(a.config, R); st = f'{R}/state'; os.makedirs(st, exist_ok=True); os.makedirs(f'{R}/logs', exist_ok=True)
    mark = lambda n, k: f'{st}/{n}.{k}'; done = lambda n: os.path.exists(mark(n, 'done')); fail = lambda n: os.path.exists(mark(n, 'failed'))
    if a.retry: [os.remove(mark(n, 'failed')) for n in T if fail(n)]
    if a.list:
        for n, (c, d, th) in T.items(): print('%-9s %-14s %2d threads  %s' % ('done' if done(n) else 'FAILED' if fail(n) else 'to do', n, th, c.replace(R, '$R')))
        return
    if done('figures'): os.remove(mark('figures', 'done'))                             # always redrawn
    sel = [n for n in T if re.search(a.only, n)]; run = {}; t0 = time.time(); say = lambda *x: print('[%7.0f s]' % (time.time() - t0), *x, flush=True)
    order = sorted(sel, key=lambda n: (0 if 'L99' in n else 1 if n.startswith('fd') else 2))
    try:
        while True:
            for n, (p, th, s) in list(run.items()):
                if p.poll() is None: continue
                open(mark(n, 'done' if p.returncode == 0 else 'failed'), 'w').write(str(time.time() - s)); del run[n]; say('done  ' if p.returncode == 0 else 'FAILED', n, '%.0f s' % (time.time() - s))
            todo = [n for n in order if not done(n) and not fail(n) and n not in run]; free = a.cores - sum(v[1] for v in run.values())
            for n in todo:
                c, d, th = T[n]; th = min(th, a.cores)
                if n == 'figures': ok = not [x for x in d if x in todo or x in run]          # drawn with what is available
                else: ok = all(done(x) for x in d)
                if ok and th <= free:
                    env = dict(os.environ, OMP_NUM_THREADS=str(th), MKL_NUM_THREADS=str(th)); cmd = [sys.executable, '-u', os.path.join(SRC, c.split()[0])] + c.split()[1:]
                    run[n] = (subprocess.Popen(cmd, stdout=open(f'{R}/logs/{n}.log', 'a'), stderr=subprocess.STDOUT, env=env, cwd=SRC), th, time.time()); free -= th; say('start ', n, f'({th} threads)')
            if not run:
                if todo: say('blocked (dependency failed or not selected):', *todo)
                break
            time.sleep(1)
    except KeyboardInterrupt:
        for p, _, _ in run.values(): p.terminate()
        [p.wait() for p, _, _ in run.values()]; say('interrupted; run the same command again to resume')
    say('results in', R)


if __name__ == '__main__': main()
