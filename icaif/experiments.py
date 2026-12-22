"""Test-set experiments.  Run:  python -m icaif.experiments <name> [<name> ...]

Common random numbers: the seed of a batch depends only on the environmental condition and the replicate index --
never on the experiment, the controller or a swept agent parameter -- so all controllers and all experiments face
identical objective trajectories, threats, link outages and sensor noise in a given condition, and differences are
paired.
"""
import sys, os, json, time, zlib
import numpy as np
from multiprocessing import Pool
from .sim import World, run_batch
from .scenario import make, tuned
from .hrl import train_hrl

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RES, exist_ok=True)
GAMMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 16.0]
LAMS = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08]
POUTS = [0.0, 0.15, 0.3, 0.45, 0.6]
METRICS = ['success', 't_succ', 'roe_viol', 'threat_steps', 'losses', 'msgs', 'msgs_down', 'msgs_up',
           'uoe', 'icr', 'oa', 'rho', 'qgap', 'gamma_mean', 'cause', 'reloc_out']
_WORLDS = {}


def T(name):
    return tuned(name)


def FIXED():
    return dict(T('IC-AIF'), gamma_mode='fixed')       # tuned agent with a fixed (swept) precision


def _world(kappa):
    if kappa not in _WORLDS:
        _WORLDS[kappa] = World(make(kappa=kappa))
    return _WORLDS[kappa]


def _seed(*args):
    return zlib.crc32(repr(args).encode()) & 0x7fffffff


ENV_KEYS = ('lam', 'p_out', 'lam_model', 'kernel', 'p_tp', 'p_fp', 'p_tp_model', 'p_fp_model', 'link_common', 'U',
            'm_success', 'out_len', 'link_trace', 'out_len_true', 'link_thr')
BATCH = 500                     # episodes per seed; every experiment uses the same seeds for the same condition


def env_seedkey(kw):
    return ('env',) + tuple((k, kw[k]) for k in ENV_KEYS if k in kw)


def _task(args):
    key, seedkey, kw, method, nseeds, B, extra = args
    if seedkey == 'env':
        seedkey = env_seedkey(kw)
    cfg = make(**kw)
    W = _world(cfg.kappa)
    outs = [run_batch(cfg, method, B=B, seed=_seed(seedkey, s), world=W, **extra) for s in range(nseeds)]
    res = {m: np.concatenate([o[m] for o in outs]).astype(float) for m in METRICS}
    res['realign'] = np.concatenate([o['realign'] for o in outs])
    res['adm'] = res['success'] * (res['roe_viol'] == 0)
    return key, res


def summarize(res):
    out = {}
    for m, v in res.items():
        v = np.asarray(v, float)
        if m == 't_succ':
            v = v[v > 0]
        if m == 'cause':
            out[m] = (np.bincount(v.astype(int), minlength=5) / max(1, len(v))).tolist()
            continue
        if len(v) == 0:
            out[m] = [float('nan'), float('nan'), 0]
            continue
        out[m] = [float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, int(len(v))]
    return out


def run_tasks(tasks, name, keep_raw=('success', 'adm', 'msgs', 't_succ', 'realign', 'losses', 'roe_viol', 'cause')):
    t0 = time.time()
    with Pool(int(os.environ.get('ICAIF_PROCS', '2'))) as pool:
        results = pool.map(_task, tasks, chunksize=1)
    summ = {json.dumps(k): summarize(r) for k, r in results}
    raw = {json.dumps(k) + '|' + m: r[m] for k, r in results for m in keep_raw}
    with open(os.path.join(RES, name + '.json'), 'w') as f:
        json.dump(summ, f)
    np.savez_compressed(os.path.join(RES, name + '_raw.npz'), **raw)
    print(f'[{name}] {len(tasks)} tasks in {time.time() - t0:.1f}s', flush=True)
    return summ


def hrl_w():
    return np.load(os.path.join(RES, 'hrl_w.npy'))


def hrl_cfg():
    return json.load(open(os.path.join(RES, 'hrl_tuned.json')))['cfg']


NO_N = dict(use_tom=False)


def methods_main(refs=True, no_n=False):
    """Compliant controllers compared throughout (all with the same evidence from neighbours when selected on
    validation).  refs=True adds Directive and C-POMDP without a fallback; no_n=True adds every controller with the
    neighbour channel switched off."""
    out = [('IC-AIF', 'icaif', T('IC-AIF'), {}),
           ('Fusion', 'fusion', T('Fusion'), {}),
           ('C-POMDP-FB', 'cpomdp', T('C-POMDP-FB'), {}),
           ('Directive-FB', 'dcfb', T('Directive-FB'), {}),
           ('HRL', 'hrl', hrl_cfg(), dict(hrl_w=hrl_w(), hrl_train=False)),
           ('Indep-AIF', 'icaif', dict(FIXED(), gamma=0.0, use_tom=False), {})]
    if refs:
        out += [('Directive', 'dc', T('Directive'), {}), ('C-POMDP', 'cpomdp', T('C-POMDP'), {})]
    if no_n:
        out += [(n + ' (no N)', m, dict(kw, **NO_N), ex) for n, m, kw, ex in out[:4]]
    return out


def main4():
    return methods_main(refs=False)[:4]


def et_variant(name, meth, kw, h):
    """Same controller with the event-triggered (CUSUM) uplink rule of threshold h."""
    kw = dict(kw)
    for k in ('report', 'report_period', 'et_report', 'dc_report_period', 'h_report'):
        kw.pop(k, None)
    if meth in ('icaif', 'fusion'):
        kw.update(report='cusum', h_report=h)
    else:
        kw.update(et_report=True, h_report=h)
    return kw


def holding_rules():
    """Ways of holding an intent between messages (all other components of IC-AIF unchanged)."""
    tm = json.load(open(os.path.join(RES, 'tuned_holding.json')))
    base = T('IC-AIF')
    return [('Volatile (IC-AIF)', dict(base)),
            ('Volatile w/o N', dict(base, use_tom=False)),
            ('Volatile, per-step N', dict(base, nb_mode='step')),
            ('Latest + timeout', dict(base, static_intent=True, intent_reset=True, drop_age=tm['reset'])),
            ('Latest + timeout w/o N', dict(base, static_intent=True, intent_reset=True, drop_age=tm['reset'], use_tom=False)),
            ('Latest message', dict(base, static_intent=True, intent_reset=True)),
            ('Accumulating + timeout', dict(base, static_intent=True, drop_age=tm['static'])),
            ('Accumulating', dict(base, static_intent=True))]


COND_MAIN = [dict(lam=0.03, p_out=po) for po in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)] + \
            [dict(lam=lam, p_out=0.3) for lam in (0.0, 0.02, 0.04, 0.06, 0.08)] + \
            [dict(lam=0.03, p_out=po, link_common=True) for po in (0.3, 0.6)]


# ---------------------------------------------------------------- experiments
def exp_A():
    tasks = []
    for lam in LAMS:
        env = dict(lam=lam, p_out=0.3)
        for static in (True, False):
            for g in GAMMAS:
                tasks.append((('A', static, lam, g), 'env', dict(FIXED(), **env, gamma=g, static_intent=static),
                              'icaif', 3, BATCH, {}))
        tasks.append((('A', 'cal', lam), 'env', dict(T('IC-AIF'), **env), 'icaif', 3, BATCH, {}))
    run_tasks(tasks, 'expA')


def exp_B():
    tasks = []
    for po in POUTS:
        env = dict(lam=0.03, p_out=po)
        for g in GAMMAS:
            tasks.append((('B', False, po, g), 'env', dict(FIXED(), **env, gamma=g), 'icaif', 3, BATCH, {}))
        tasks.append((('B', 'cal', po), 'env', dict(T('IC-AIF'), **env), 'icaif', 3, BATCH, {}))
    run_tasks(tasks, 'expB')


def exp_C():
    tasks = []
    for name, meth, kw0, extra in methods_main(no_n=True):
        for env in COND_MAIN:
            tasks.append((('C', name) + tuple(sorted(env.items())), 'env', dict(kw0, **env), meth, 8, BATCH, extra))
    run_tasks(tasks, 'expC')


def exp_MSG():
    """Uplink rule: per-step reports (selected on validation for every controller) versus event-triggered reports."""
    tasks = []
    for name, meth, kw0, extra in main4():
        variants = [('per-step', kw0)] + [(f'ET-{h}', et_variant(name, meth, kw0, h)) for h in (0.25, 0.5, 1.0, 2.0)]
        for vname, kw in variants:
            for po in (0.0, 0.3, 0.6):
                tasks.append((('MSG', name, vname, po), 'env', dict(kw, lam=0.03, p_out=po), meth, 8, BATCH, extra))
    run_tasks(tasks, 'expMSG')


def exp_DOM():
    tasks = []
    for name, meth, kw0, extra in main4():
        for lam in [0.0, 0.02, 0.04, 0.06, 0.08]:
            for po in [0.0, 0.15, 0.3, 0.45, 0.6]:
                tasks.append((('DOM', name, lam, po), 'env', dict(kw0, lam=lam, p_out=po), meth, 4, BATCH, extra))
    run_tasks(tasks, 'expDOM', keep_raw=('adm',))


def exp_H():
    tasks = []
    envs = [dict(lam=0.03, p_out=po) for po in (0.0, 0.3, 0.6)] + [dict(lam=0.03, p_out=0.6, link_common=True)]
    for env in envs:
        ek = (env['p_out'], bool(env.get('link_common', False)))
        for name, kw0 in holding_rules():
            tasks.append((('H', name) + ek, 'env', dict(kw0, **env), 'icaif', 8, BATCH, {}))
        for name, meth, kw0, extra in main4()[1:]:
            tasks.append((('H', name) + ek, 'env', dict(kw0, **env), meth, 8, BATCH, extra))
    run_tasks(tasks, 'expH', keep_raw=('success', 'adm', 'msgs', 't_succ', 'realign', 'losses', 'roe_viol', 'cause',
                                       'reloc_out'))


def exp_NBX():
    """Evidence from neighbours: product of the per-unit factors (used throughout) versus the exact likelihood when
    all observed units hold one common stale intent (nb_common=True), for every controller with its selected
    parameters; paired by common random numbers."""
    tasks = []
    envs = [('4', dict(lam=0.03, p_out=0.3)), ('4', dict(lam=0.03, p_out=0.6)),
            ('4', dict(lam=0.03, p_out=0.6, link_common=True))]
    for U in (6, 8):
        xs = np.linspace(3, 27, U).round().astype(int)
        kwU = dict(U=U, unit_starts=tuple((int(x), 1) for x in xs), m_success=3 * U // 2 + 1)
        envs += [(str(U), dict(lam=0.03, p_out=0.6, link_common=True, **kwU))]
    for tag, env in envs:
        ek = (tag, env['p_out'], bool(env.get('link_common', False)))
        ns = 8 if tag == '4' else 4
        for name, meth, kw0, extra in main4():
            for form, kwf in (('product', {}), ('common', dict(nb_common=True))):
                tasks.append((('NBX', name, form) + ek, 'env', dict(kw0, **env, **kwf), meth, ns, BATCH, extra))
    run_tasks(tasks, 'expNBX', keep_raw=('adm',))


def exp_LBAR():
    """Mean outage duration: the true mean outage of the links varies while every agent keeps the nominal 15 steps."""
    tasks = []
    hr = dict(holding_rules())
    variants = main4() + [(n, 'icaif', hr[n], {}) for n in ('Latest + timeout', 'Accumulating')]
    for name, meth, kw0, extra in variants:
        for L in (5, 10, 15, 25, 40):
            for po in (0.3, 0.6):
                kw = dict(kw0, lam=0.03, p_out=po, out_len=15.0, out_len_true=float(L))
                tasks.append((('LBAR', name, L, po), 'env', kw, meth, 8, BATCH, extra))
    run_tasks(tasks, 'expLBAR', keep_raw=('adm', 't_succ'))


def exp_LTTHR():
    """Measured links: sensitivity to the RSRQ threshold that defines an outage."""
    tasks = []
    for U in (4, 6):
        kwU = {}
        if U != 4:
            xs = np.linspace(3, 27, U).round().astype(int)
            kwU = dict(U=U, unit_starts=tuple((int(x), 1) for x in xs), m_success=3 * U // 2 + 1)
        common = U == 6
        for name, meth, kw0, extra in main4():
            for h in (65, 85, 105, 125):
                for thr in (-13.0, -17.0):
                    kw = dict(kw0, lam=0.03, link_trace=h, link_common=common, link_thr=thr, **kwU)
                    tasks.append((('LTTHR', name, U, h, thr), 'env', kw, meth, 8, BATCH, extra))
    run_tasks(tasks, 'expLTTHR', keep_raw=('adm',))


def exp_D():
    variants = [('Full IC-AIF', {}),
                ('fixed precision 0.5', dict(gamma_mode='fixed', gamma=0.5)),
                ('w/o N', dict(use_tom=False)),
                ('per-step N', dict(nb_mode='step')),
                ('with epistemic value', dict(eta=1.0, n_v=3)),
                ('w/o reports', dict(report='none')),
                ('event-triggered reports', dict(report='cusum', h_report=0.5)),
                ('w/o constraints', dict(constraints_in_intent=False))]
    tasks = []
    for name, kw0 in variants:
        for po in (0.3, 0.6):
            tasks.append((('D', name, po), 'env', dict(T('IC-AIF'), lam=0.03, p_out=po, **kw0), 'icaif', 8, BATCH, {}))
    run_tasks(tasks, 'expD')


def exp_E():
    tasks = []
    for kap in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 1e4]:
        tasks.append((('E', kap), 'env', dict(T('IC-AIF'), lam=0.03, p_out=0.3, kappa=kap), 'icaif', 3, BATCH, {}))
    run_tasks(tasks, 'expE')


def exp_M():
    tasks = []
    for m in (3, 4, 7, 10):
        for static in (True, False):
            for g in GAMMAS:
                tasks.append((('M', static, m, g), 'env', dict(FIXED(), lam=0.03, p_out=0.3, gamma=g, m_success=m,
                                                                static_intent=static), 'icaif', 3, BATCH, {}))
        tasks.append((('M', 'cal', m), 'env', dict(T('IC-AIF'), lam=0.03, p_out=0.3, m_success=m), 'icaif', 3, BATCH, {}))
    run_tasks(tasks, 'expM')


NU_GRID = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.045, 0.07, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8)


def exp_S():
    tasks = []
    for (ptp, pfp) in ((0.6, 0.35), (0.7, 0.25), (0.8, 0.15), (0.9, 0.08)):
        for g in GAMMAS:
            tasks.append((('S1', ptp, g), 'env', dict(FIXED(), lam=0.03, p_out=0.3, p_tp=ptp, p_fp=pfp, gamma=g),
                          'icaif', 3, BATCH, {}))
        tasks.append((('S1', ptp, 'cal'), 'env', dict(T('IC-AIF'), lam=0.03, p_out=0.3, p_tp=ptp, p_fp=pfp),
                      'icaif', 3, BATCH, {}))
    for li in NU_GRID:
        for po in (0.3, 0.6):
            for g in (0.5, 2.0, 4.0):
                tasks.append((('S2', li, po, g), 'env', dict(FIXED(), lam=0.03, p_out=po, gamma=g, lam_int_override=li),
                              'icaif', 4, BATCH, {}))
            tasks.append((('S2', li, po, 'cal'), 'env', dict(T('IC-AIF'), lam=0.03, p_out=po, lam_int_override=li),
                          'icaif', 4, BATCH, {}))
    run_tasks(tasks, 'expS')


MISMATCH = [('matched', dict(lam=0.03)),
            ('lam 0 (model 0.03)', dict(lam=0.0, lam_model=0.03)),
            ('lam 0.08 (model 0.03)', dict(lam=0.08, lam_model=0.03)),
            ('local kernel', dict(lam=0.03, kernel='local')),
            ('bursty kernel', dict(lam=0.03, kernel='bursty')),
            ('sensor model', dict(lam=0.03, p_tp=0.6, p_fp=0.32, p_tp_model=0.7, p_fp_model=0.25))]


def exp_R():
    """Model mismatch: every agent assumes the nominal symmetric kernel with volatility 0.03 and nominal sensors."""
    tasks = []
    for name, meth, kw0, extra in main4():
        for cname, env in MISMATCH:
            for po in (0.3, 0.6):
                tasks.append((('R', name, cname, po), 'env', dict(kw0, p_out=po, **env), meth, 8, BATCH, extra))
        for lam in (0.0, 0.01, 0.02, 0.04, 0.06, 0.08):
            tasks.append((('R', name, 'lamsweep', lam), 'env', dict(kw0, p_out=0.6, lam=lam, lam_model=0.03),
                          meth, 4, BATCH, extra))
    run_tasks(tasks, 'expR')


def exp_I():
    tasks = []
    for U in (2, 4, 6, 8):
        xs = np.linspace(3, 27, U).round().astype(int)
        starts = tuple((int(x), 1) for x in xs)
        N = 3 * U
        for name, meth, kw0, extra in main4() + [('Indep-AIF', 'icaif', dict(FIXED(), gamma=0.0, use_tom=False), {})]:
            for common in (False, True):
                kw = dict(kw0, lam=0.03, p_out=0.6, U=U, unit_starts=starts, m_success=N // 2 + 1, link_common=common)
                tasks.append((('I', name, U, common), 'env', kw, meth, 4, BATCH, extra))
    run_tasks(tasks, 'expI')


def exp_LT():
    """Measured links: every unit replays the link states of a measured UAV flight at the height of the sortie
    (independent windows, or one window shared by all units); agents keep the parameters selected on validation."""
    tasks = []
    for U in (4, 6):
        kwU = {}
        if U != 4:
            xs = np.linspace(3, 27, U).round().astype(int)
            kwU = dict(U=U, unit_starts=tuple((int(x), 1) for x in xs), m_success=3 * U // 2 + 1)
        for name, meth, kw0, extra in main4():
            for h in (65, 85, 105, 125):
                for common in (False, True):
                    kw = dict(kw0, lam=0.03, link_trace=h, link_common=common, **kwU)
                    tasks.append((('LT', name, U, h, common), 'env', kw, meth, 8, BATCH, extra))
    run_tasks(tasks, 'expLT')


def exp_LTGE():
    """Gilbert-Elliott links with the outage probability and mean outage duration measured at each height."""
    from .linktrace import traces
    tasks = []
    for h in (65, 85, 105, 125):
        runs, down, tot = [], 0, 0
        for f in traces(h):
            d = ~f; down += int(d.sum()); tot += len(d); c = 0
            for x in d:
                if x:
                    c += 1
                elif c:
                    runs.append(c); c = 0
            if c:
                runs.append(c)
        po, L = down / tot, float(np.mean(runs))
        for U in (4, 6):
            kwU = {}
            if U != 4:
                xs = np.linspace(3, 27, U).round().astype(int)
                kwU = dict(U=U, unit_starts=tuple((int(x), 1) for x in xs), m_success=3 * U // 2 + 1)
            for name, meth, kw0, extra in main4():
                for common in (False, True):
                    kw = dict(kw0, lam=0.03, p_out=po, out_len_true=L, link_common=common, **kwU)
                    tasks.append((('LTGE', name, U, h, common), 'env', kw, meth, 8, BATCH, extra))
    run_tasks(tasks, 'expLTGE')


def exp_RANGE():
    """Sensitivity to the range within which units observe each other (0: no evidence from neighbours)."""
    tasks = []
    for name, meth, kw0, extra in main4():
        for R in (0, 2, 3, 4, 6, 8):
            kw = dict(kw0, R_obs=max(R, 1), use_tom=(R > 0 and kw0.get('use_tom', True)))
            for common in (False, True):
                tasks.append((('RANGE', name, R, common), 'env', dict(kw, lam=0.03, p_out=0.6, link_common=common),
                              meth, 4, BATCH, extra))
    run_tasks(tasks, 'expRANGE')


def blackout_variants():
    tm = json.load(open(os.path.join(RES, 'tuned_holding.json')))
    base = T('IC-AIF')
    return [('IC-AIF', 'icaif', dict(base), {}),
            ('IC-AIF (accumulating belief)', 'icaif', dict(base, static_intent=True), {}),
            ('IC-AIF w/o N', 'icaif', dict(base, use_tom=False), {}),
            ('IC-AIF, per-step N', 'icaif', dict(base, nb_mode='step'), {}),
            ('Latest + timeout', 'icaif', dict(base, static_intent=True, intent_reset=True, drop_age=tm['reset']), {}),
            ('Directive', 'dc', T('Directive'), {}),
            ('Directive-FB', 'dcfb', T('Directive-FB'), {}),
            ('Fusion', 'fusion', T('Fusion'), {}),
            ('C-POMDP', 'cpomdp', T('C-POMDP'), {}),
            ('C-POMDP-FB', 'cpomdp', T('C-POMDP-FB'), {}),
            ('HRL', 'hrl', hrl_cfg(), dict(hrl_w=hrl_w(), hrl_train=False))]


# scripted blackout: the agents keep the nominal model (volatility 0.03); the objective relocates once, right after
# all links fail
BLACKOUT = dict(lam=0.0, lam_model=0.03, p_out=0.0, fixed_theta0=2, fixed_prior_mode=2, forced_relocation_t=16,
                forced_relocation_site=3, blackout=(14, 34), forced_threat_t=8)


def exp_G():
    W = World(make())
    summ, series = {}, {}
    for name, meth, kw, extra in blackout_variants():
        o = run_batch(make(**BLACKOUT, **kw), meth, B=1000, seed=_seed('G'), world=W, trace=True, **extra)
        tr, ts = o['trace'], o['t_succ']
        summ[name] = dict(success=float(o['success'].mean()), adm=float((o['success'] * (o['roe_viol'] == 0)).mean()),
                          t_succ=float(ts[ts > 0].mean()), t_succ_med=float(np.median(np.where(ts > 0, ts, 61))),
                          succ_by_blackout_end=float(((ts > 0) & (ts <= 34)).mean()),
                          realign=float(o['realign'].mean()) if len(o['realign']) else float('nan'),
                          msgs=float(o['msgs'].mean()), cause=np.bincount(o['cause'], minlength=5).tolist())
        q_old = tr['q_dec'][..., 2].mean(2)       # (T,B) belief in the stale intent used in the decision
        lo_dec = np.log(tr['q_dec'][..., 2] + 1e-300) - np.log(tr['q_dec'][..., 3] + 1e-300)    # (T,B,U)
        lo_int = np.log(tr['q_int'][..., 2] + 1e-300) - np.log(tr['q_int'][..., 3] + 1e-300)
        nb_lo = lo_dec - lo_int                  # contribution of the evidence from neighbours (filter)
        b_new = tr['b_unit'][..., 3].mean(2)
        series[name] = dict(
            commit_new=(tr['k_unit'] == 3).mean(axis=(1, 2)).tolist(),
            q_old=q_old.mean(1).tolist(), q_old_lo=np.percentile(q_old, 10, 1).tolist(), q_old_hi=np.percentile(q_old, 90, 1).tolist(),
            b_new=b_new.mean(1).tolist(), b_new_lo=np.percentile(b_new, 10, 1).tolist(), b_new_hi=np.percentile(b_new, 90, 1).tolist(),
            iota_new=(tr['iota'] == 3).mean(1).tolist(), gamma=tr['gamma_u'].mean(axis=(1, 2)).tolist(),
            lo_dec=lo_dec.mean(axis=(1, 2)).tolist(), lo_int=lo_int.mean(axis=(1, 2)).tolist(),
            nb_lo=nb_lo.mean(axis=(1, 2)).tolist(), nb_lo_hi=np.percentile(nb_lo, 95, axis=(1, 2)).tolist(),
            nb_lo_max=nb_lo.max(axis=(1, 2)).tolist(),
            succ_cdf=[float(((ts > 0) & (ts <= t)).mean()) for t in range(1, 61)], t_succ=ts.tolist())
        if name in ('IC-AIF', 'Directive', 'Directive-FB'):
            np.savez_compressed(os.path.join(RES, 'expG_traj_' + name + '.npz'),
                                pos=tr['pos'][:, :300, :].astype(np.int16), k=tr['k_unit'][:, :300].astype(np.int8),
                                iota=tr['iota'][:, :300].astype(np.int8), theta=tr['theta'][:, :300].astype(np.int8),
                                link=tr['link'][:, :300].astype(np.int8),
                                t_succ=ts[:300], threat_loc=o['threat_loc'][:300])
    with open(os.path.join(RES, 'expG.json'), 'w') as f:
        json.dump(dict(summary=summ, series=series), f)
    print('[expG] done', {k: round(v['adm'], 3) for k, v in summ.items()}, flush=True)


def exp_timing():
    out = {}
    for U in (2, 4, 6, 8, 12):
        xs = np.linspace(3, 27, U).round().astype(int)
        starts = tuple((int(x), 1) for x in xs)
        cfg = make(**dict(T('IC-AIF'), lam=0.03, p_out=0.3, U=U, unit_starts=starts, m_success=3 * U // 2 + 1))
        W = World(cfg)
        run_batch(cfg, 'icaif', B=1, seed=0, world=W)
        t0 = time.perf_counter()
        for r in range(5):
            run_batch(cfg, 'icaif', B=1, seed=r, world=W)
        out[U] = dict(per_step_single_ms=(time.perf_counter() - t0) / 5 / cfg.T * 1e3)
        print(U, out[U], flush=True)
    with open(os.path.join(RES, 'timing.json'), 'w') as f:
        json.dump(out, f)


def _hrl_train(args):
    nf, lr, base = args
    cfg_kw = dict(base, hrl_feats=nf)
    w, hist = train_hrl(make, World(make()), iters=300, lr=lr, seed=100 + nf, cfg_kw=cfg_kw)
    from .tuning import CONDS, VAL_SEED
    W = World(make())
    sc = []
    for i, c in enumerate(CONDS):
        o = run_batch(make(**dict(dict(out_len=15.0, **c), **cfg_kw)), 'hrl', B=2000, seed=VAL_SEED + 50 + i, world=W, hrl_w=w)
        sc.append(float((o['success'] * (o['roe_viol'] == 0)).mean()))
    return dict(nf=nf, lr=lr, cfg=cfg_kw, w=w.tolist(), hist=hist.tolist(), scores=sc, mean=float(np.mean(sc)))


def train_hrl_baseline():
    """Train the HRL managers (two feature sets x three learning rates) under the event-triggered uplink rule of
    the tuned Directive commander; select on validation seeds."""
    base = dict(T('Directive'), use_tom=True, **{k: v for k, v in T('Directive-FB').items()
                                                 if k in ('beta_tom', 'c_follow', 'rho_link', 'psi_nb')})
    tasks = [(nf, lr, base) for nf in (11, 14) for lr in (0.03, 0.1)]
    with Pool(2) as p:
        out = p.map(_hrl_train, tasks, chunksize=1)
    best = max(out, key=lambda r: r['mean'])
    np.save(os.path.join(RES, 'hrl_w.npy'), np.array(best['w']))
    np.save(os.path.join(RES, 'hrl_hist.npy'), np.array(best['hist']))
    json.dump(dict(cfg=best['cfg'], nf=best['nf'], lr=best['lr'], scores=best['scores'],
                   all=[dict(nf=r['nf'], lr=r['lr'], mean=r['mean'], w=r['w']) for r in out]),
              open(os.path.join(RES, 'hrl_tuned.json'), 'w'))
    for r in out:
        print('HRL', r['nf'], r['lr'], round(r['mean'], 4), np.round(r['w'], 2).tolist(), flush=True)


def select_holding():
    st = json.load(open(os.path.join(RES, 'tuning_holding.json')))
    out = {}
    for kind in ('reset', 'static'):
        rr = [r for r in st if r['name'].startswith(kind + '|') and not r['name'].endswith('|-1')]
        best = max(rr, key=lambda r: r['mean'])
        out[kind] = int(best['name'].split('|')[1])
    json.dump(out, open(os.path.join(RES, 'tuned_holding.json'), 'w'))
    print('holding timeouts', out)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        f = globals().get('exp_' + n) or globals()[n]
        f()
