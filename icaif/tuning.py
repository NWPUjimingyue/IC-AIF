"""Hyper-parameter selection on validation seeds (disjoint from all test seeds).

Protocol (identical for every controller):
  stage 1  at most 64 configurations per controller (the full grid when it is smaller, otherwise a random sample
           of the grid), 600 episodes per validation condition;
  stage 2  the 8 best configurations re-evaluated on 2000 fresh validation episodes per condition;
  stage 3  one-at-a-time sweeps of every parameter of the stage-2 winner over its full grid (2000 episodes per
           condition); the best value of each sweep is adopted, which also yields the sensitivity table.
Score: mean admissible success rate over the six validation conditions (the last with one link state shared by all units).

Run:  python -m icaif.tuning          (writes results/tuning_stage{1,2,3}.json and results/tuned.json)
"""
import os, json, itertools, time, sys
import numpy as np
from multiprocessing import Pool
from .sim import World, run_batch
from .scenario import make

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
CONDS = [dict(lam=0.0, p_out=0.0), dict(lam=0.03, p_out=0.0), dict(lam=0.03, p_out=0.3),
         dict(lam=0.03, p_out=0.6), dict(lam=0.06, p_out=0.3), dict(lam=0.03, p_out=0.6, link_common=True)]
VAL_SEED = 900000
_W = {}

# uplink (report) rules, part of every controller's search space
def _uplink(method, code):
    if code[0] == 'p':                       # periodic reports every n steps
        n = int(code[1:])
        if method in ('icaif', 'fusion'):
            return dict(report='periodic', report_period=n)
        if method == 'cpomdp':
            return dict(et_report=False)     # the centralised planner receives every detection (n = 1)
        return dict(et_report=False, dc_report_period=n)
    h = float(code[1:])                      # event-triggered (CUSUM) reports with threshold h
    if method in ('icaif', 'fusion'):
        return dict(report='cusum', h_report=h)
    return dict(et_report=True, h_report=h)


UP_LOCAL = ['p1', 'p2', 'p5', 'e0.25', 'e0.5', 'e1', 'e2']
UP_CP = ['p1', 'e0.25', 'e0.5', 'e1', 'e2']
# controller -> (simulator method, fixed settings, search space)
NB = dict(beta_tom=[0.5, 1.0, 2.0, 4.0, 8.0, 16.0], c_follow=[0.4, 0.6, 0.8, 0.9, 0.95], rho_link=[0.0, 0.5, 1.0],
          psi_nb=[0.02, 0.05, 0.1, 0.2, 0.3])
SPACES = {
    'IC-AIF': ('icaif', dict(gamma_mode='calibrated'),
               dict(premium=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0], zeta=[0.0, 0.1, 0.2, 0.5],
                    lam_int_extra=[0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12], eta=[0.0, 0.5, 1.0, 2.0],
                    uplink=UP_LOCAL, alpha=[0.02, 0.04, 0.08, 0.12, 0.16, 0.24], n_v=[1, 3],
                    h_cmd=[0.0, 0.05, 0.1, 0.15, 0.25], **NB)),
    'Directive': ('dc', dict(use_tom=False),
                  dict(h_cmd=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35], uplink=UP_LOCAL)),
    'Directive-FB': ('dcfb', dict(),
                     dict(fb_steps=[0, 1, 2, 3, 5, 8, 12], h_cmd=[0.0, 0.05, 0.1, 0.15, 0.25],
                          alpha=[0.02, 0.04, 0.08, 0.12, 0.16, 0.24], eta=[0.0, 1.0], uplink=UP_LOCAL,
                          use_tom=[False, True], **NB)),
    'Fusion': ('fusion', dict(),
               dict(fuse_w=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0], h_cmd=[0.0, 0.05, 0.1, 0.15, 0.25],
                    alpha=[0.02, 0.04, 0.08, 0.12, 0.16, 0.24], uplink=UP_LOCAL, eta=[0.0, 1.0], zeta=[0.0, 0.2],
                    fuse_lam_extra=[0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12],
                    use_tom=[False, True], **NB)),
    'C-POMDP': ('cpomdp', dict(use_tom=False),
                dict(cpomdp_dist=[0.0, 0.0025, 0.005, 0.01, 0.02, 0.04], cpomdp_hyst=[0.0, 0.025, 0.05, 0.1, 0.2],
                     uplink=UP_CP)),
    'C-POMDP-FB': ('cpomdp', dict(cp_fb=True),
                   dict(cpomdp_dist=[0.0, 0.0025, 0.005, 0.01, 0.02, 0.04], cpomdp_hyst=[0.0, 0.025, 0.05, 0.1, 0.2],
                        fb_steps=[0, 1, 2, 3, 5, 8, 12], alpha=[0.02, 0.04, 0.08, 0.12, 0.16, 0.24], uplink=UP_CP,
                        use_tom=[False, True], **NB)),
}
ANCHOR = {}
BUDGET = 64


def _world():
    if 'w' not in _W:
        _W['w'] = World(make())
    return _W['w']


def _py(x):
    return float(x) if isinstance(x, (float, np.floating)) else int(x)


def configs(name, rng):
    meth, fixed, space = SPACES[name]
    keys = list(space)
    grid = list(itertools.product(*[space[k] for k in keys]))
    if len(grid) <= BUDGET:
        sel = grid
    else:
        idx = rng.choice(len(grid), BUDGET, replace=False)
        sel = [grid[i] for i in idx]
    out = [dict(fixed, **{k: (v if k == 'uplink' else _py(v)) for k, v in zip(keys, g)}) for g in sel]
    return out


def expand(method, kw):
    """Replace the 'uplink' code by simulator settings."""
    kw = dict(kw)
    code = kw.pop('uplink', None)
    if code is not None:
        kw.update(_uplink(method, code))
    return kw


def evaluate(args):
    name, meth, kw, B, seed0, extra = args
    W = _world()
    scores = []
    for i, c in enumerate(CONDS):
        o = run_batch(make(**dict(dict(out_len=15.0, **c), **expand(meth, kw))), meth, B=B, seed=seed0 + i, world=W, **extra)
        scores.append(float((o['success'] * (o['roe_viol'] == 0)).mean()))
    return dict(name=name, method=meth, kw=kw, scores=scores, mean=float(np.mean(scores)))


def _pool_map(tasks):
    with Pool(2) as p:
        return p.map(evaluate, tasks, chunksize=1)


def stage1(names=None):
    rng = np.random.default_rng(2024)
    names = names or list(SPACES)
    tasks = []
    for n in names:
        meth = SPACES[n][0]
        for kw in configs(n, rng):
            tasks.append((n, meth, kw, 600, VAL_SEED, {}))
    t0 = time.time()
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_stage1.json'), 'w'))
    print('stage1', len(tasks), 'configs', round(time.time() - t0), 's', flush=True)
    return out


def stage2():
    st = json.load(open(os.path.join(RES, 'tuning_stage1.json')))
    tasks = []
    for n in SPACES:
        rr = sorted([r for r in st if r['name'] == n], key=lambda r: -r['mean'])[:8]
        tasks += [(n, r['method'], r['kw'], 2000, VAL_SEED + 50, {}) for r in rr]
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_stage2.json'), 'w'))
    for n in SPACES:
        rr = sorted([r for r in out if r['name'] == n], key=lambda r: -r['mean'])
        print(n, round(rr[0]['mean'], 4), rr[0]['kw'], flush=True)
    return out


def stage3():
    """One-at-a-time sweeps around each stage-2 winner (coordinate refinement + sensitivity)."""
    st2 = json.load(open(os.path.join(RES, 'tuning_stage2.json')))
    tasks = []
    best = {}
    for n, (meth, fixed, space) in SPACES.items():
        win = max([r for r in st2 if r['name'] == n], key=lambda r: r['mean'])['kw']
        best[n] = win
        for k, vals in space.items():
            for v in vals:
                tasks.append((n + '|' + k, meth, dict(win, **{k: (v if k == 'uplink' else _py(v))}), 2000, VAL_SEED + 50, {}))
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_stage3.json'), 'w'))
    tuned = {}
    for n, (meth, fixed, space) in SPACES.items():
        kw = dict(best[n])
        for k in space:
            rr = [r for r in out if r['name'] == n + '|' + k]
            top = max(rr, key=lambda r: r['mean'])
            cur = [r for r in rr if r['kw'][k] == best[n][k]][0]
            if top['mean'] > cur['mean'] + 0.004:          # adopt only clear improvements
                kw[k] = top['kw'][k]
        tuned[n] = expand(meth, kw)
        tuned[n + '|codes'] = kw
    json.dump(tuned, open(os.path.join(RES, 'tuned.json'), 'w'), indent=1)
    print(json.dumps(tuned, indent=1), flush=True)
    return tuned


def stage3_extend():
    """Grid extension where a stage-3 optimum lay on the edge of its grid: the new values are swept around the
    stage-2 winner with the same episodes and the same adoption rule as stage 3."""
    st2 = json.load(open(os.path.join(RES, 'tuning_stage2.json')))
    st3 = json.load(open(os.path.join(RES, 'tuning_stage3.json')))
    tuned = json.load(open(os.path.join(RES, 'tuned.json')))
    tasks = []
    for n, (meth, fixed, space) in SPACES.items():
        win = max([r for r in st2 if r['name'] == n], key=lambda r: r['mean'])['kw']
        for k, vals in space.items():
            done = {json.dumps(r['kw'][k]) for r in st3 if r['name'] == n + '|' + k}
            for v in vals:
                v = v if k == 'uplink' else _py(v)
                if json.dumps(v) not in done:
                    tasks.append((n + '|' + k, meth, dict(win, **{k: v}), 2000, VAL_SEED + 50, {}))
    print('extension', [(t[0], t[2][t[0].split('|')[1]]) for t in tasks], flush=True)
    out = _pool_map(tasks)
    st3 += out
    json.dump(st3, open(os.path.join(RES, 'tuning_stage3.json'), 'w'))
    for n, (meth, fixed, space) in SPACES.items():
        win = max([r for r in st2 if r['name'] == n], key=lambda r: r['mean'])['kw']
        kw = dict(win)
        for k in space:
            rr = [r for r in st3 if r['name'] == n + '|' + k]
            top = max(rr, key=lambda r: r['mean'])
            cur = [r for r in rr if r['kw'][k] == win[k]][0]
            if top['mean'] > cur['mean'] + 0.004:
                kw[k] = top['kw'][k]
        tuned[n] = expand(meth, kw)
        tuned[n + '|codes'] = kw
    json.dump(tuned, open(os.path.join(RES, 'tuned.json'), 'w'), indent=1)
    for r in out:
        print(r['name'], r['kw'][r['name'].split('|')[1]], round(r['mean'], 4), flush=True)
    print(json.dumps({k: v for k, v in tuned.items() if '|' in k}, indent=0), flush=True)


def final_check():
    """Validation score of the adopted configurations (after stage 3)."""
    tuned = json.load(open(os.path.join(RES, 'tuned.json')))
    tasks = [(n, SPACES[n][0], dict(SPACES[n][1], **kw), 2000, VAL_SEED + 50, {}) for n, kw in tuned.items() if '|' not in n]
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_final.json'), 'w'))
    for r in out:
        print(r['name'], round(r['mean'], 4), [round(x, 3) for x in r['scores']], flush=True)


REPEAT_SEED = VAL_SEED + 5000          # an independent set of validation seeds for the repeat of the selection


def stage2_repeat():
    """Stage 2 repeated on independent validation seeds: tuning noise of the selection."""
    st = json.load(open(os.path.join(RES, 'tuning_stage1.json')))
    tasks = []
    for n in SPACES:
        rr = sorted([r for r in st if r['name'] == n], key=lambda r: -r['mean'])[:8]
        tasks += [(n, r['method'], r['kw'], 2000, REPEAT_SEED, {}) for r in rr]
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_stage2_repeat.json'), 'w'))


def final_check_repeat():
    """Validation score of the adopted configurations on the independent validation seeds."""
    tuned = json.load(open(os.path.join(RES, 'tuned.json')))
    tasks = [(n, SPACES[n][0], dict(SPACES[n][1], **kw), 2000, REPEAT_SEED, {}) for n, kw in tuned.items() if '|' not in n]
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_final_repeat.json'), 'w'))


def holding_rules():
    """Validation selection of the timeout for the latest-message rule (intent holding comparison)."""
    tuned = json.load(open(os.path.join(RES, 'tuned.json')))
    base = dict(tuned['IC-AIF'])
    tasks = []
    for da in (-1, 3, 5, 8, 12, 16, 20, 30):
        tasks.append(('reset|' + str(da), 'icaif', dict(base, static_intent=True, intent_reset=True, drop_age=da),
                      2000, VAL_SEED + 50, {}))
        tasks.append(('static|' + str(da), 'icaif', dict(base, static_intent=True, drop_age=da),
                      2000, VAL_SEED + 50, {}))
    out = _pool_map(tasks)
    json.dump(out, open(os.path.join(RES, 'tuning_holding.json'), 'w'))
    for r in out:
        print(r['name'], round(r['mean'], 4), flush=True)


if __name__ == '__main__':
    steps = sys.argv[1:] or ['stage1', 'stage2', 'stage3', 'final_check', 'holding_rules']
    for s in steps:
        globals()[s]()
