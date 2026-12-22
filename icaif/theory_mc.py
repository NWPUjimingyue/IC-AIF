"""Closed-form numbers and Monte-Carlo checks of the analysis.

    python -m icaif.theory_mc [numbers] [mc] [shared]

numbers  Theorem 1 (break-even accuracy) and Corollary 1 (robust forgetting rate), printed and saved in
         results/theory_numbers.json
mc       holding error of forgetting and timeout rules (Theorem 2) and realignment (Lemma 4), results/theory.json
shared   synthetic shared outages (Theorem 3), results/theory_shared.json
"""
import os, json
import numpy as np
from math import comb

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def gaussian_team_J(gamma, s0, sv2tau, se, N, beta, rho_e, n=200000, rng=None):
    rng = rng or np.random.default_rng(0)
    sI = np.sqrt(s0 ** 2 + sv2tau)
    theta = rng.normal(0, 3.0, n)
    mu = theta + rng.normal(0, sI, n)
    xi = rng.normal(0, 1, n)
    zeta = rng.normal(0, 1, (n, N))
    eps = se * (np.sqrt(rho_e) * xi[:, None] + np.sqrt(1 - rho_e) * zeta)
    y = theta[:, None] + eps
    pe = 1 / se ** 2
    a = (gamma * mu[:, None] + pe * y) / (gamma + pe)
    acc = ((a - theta[:, None]) ** 2).mean()
    cons = ((a - a.mean(1, keepdims=True)) ** 2).mean()
    return acc + beta * cons


def J_analytic(gamma, s0, sv2tau, se, N, beta, rho_e):
    sI2 = s0 ** 2 + sv2tau
    pe = 1 / se ** 2
    w = gamma / (gamma + pe)
    c = 1 + beta * (1 - rho_e) * (N - 1) / N
    return w ** 2 * sI2 + (1 - w) ** 2 * se ** 2 * c


def gamma_star(s0, sv2tau, N, beta, rho_e):
    return (1 + beta * (1 - rho_e) * (N - 1) / N) / (s0 ** 2 + sv2tau)


def run():
    rng = np.random.default_rng(7)
    out = {}
    # m-of-N coordination game (Theorem 1)
    def PL(N, m, p):
        return sum(comb(N, j) * p ** j * (1 - p) ** (N - j) for j in range(m, N + 1))
    ps = np.linspace(0.5, 1.0, 201)
    disc = {}
    for (Nn, m) in ((4, 1), (4, 2), (4, 3), (4, 4), (12, 7)):
        disc[f'{Nn}_{m}'] = [PL(Nn, m, p) for p in ps]
    out['discrete'] = dict(p=ps.tolist(), PL=disc)
    # Lemma 4: realignment after a change of intent
    K, eps = 6, 0.05
    lm = np.log((1 - eps) * (K - 1) / eps)
    D = lm * (1 - eps - eps / (K - 1))
    delta = 0.05
    b = np.log((1 - delta) / delta)
    n0s = [0, 2, 5, 10, 20, 40, 80]
    real = {}
    real_hb = {}
    for lam_i in (0.0, 0.005, 0.02, 0.05):
        # messages spaced by the heartbeat period H = 5 (four prediction steps between messages)
        means = []
        for n0 in n0s:
            r = np.random.default_rng(23 + n0)
            M = 4000
            q = np.full((M, K), 1.0 / K)
            for _ in range(n0):
                for _h in range(5):
                    q = (1 - lam_i) * q + lam_i / (K - 1) * (1 - q)
                m = np.where(r.random(M) < eps, r.integers(1, K, M), 0)
                lik = np.where(np.arange(K)[None] == m[:, None], 1 - eps, eps / (K - 1))
                q = q * lik; q /= q.sum(1, keepdims=True); q = np.maximum(q, 1e-300); q /= q.sum(1, keepdims=True)
            cnt = np.zeros(M); fin = np.zeros(M, bool)
            for it in range(2000):
                for _h in range(5 if it > 0 else 1):
                    q = (1 - lam_i) * q + lam_i / (K - 1) * (1 - q)
                m = np.where(r.random(M) < eps, (1 + r.integers(1, K, M)) % K, 1)
                lik = np.where(np.arange(K)[None] == m[:, None], 1 - eps, eps / (K - 1))
                qn = q * lik; qn /= qn.sum(1, keepdims=True); qn = np.maximum(qn, 1e-300); qn /= qn.sum(1, keepdims=True)
                q = np.where(fin[:, None], q, qn)
                cnt += ~fin
                Lam = np.log(q[:, 1]) - np.log(q[:, 0])
                fin |= Lam >= b
                if fin.all():
                    break
            means.append(float(cnt.mean()))
        real_hb[str(lam_i)] = dict(n0=n0s, mean=means)
    # latest-message rule: every message replaces the belief, so one correct message realigns
    real_hb['latest'] = dict(n0=n0s, mean=[float(1.0 / (1 - eps))] * len(n0s))
    for lam_i in (0.0, 0.005, 0.02, 0.05):
        means, ses = [], []
        for n0 in n0s:
            r = np.random.default_rng(11 + n0)
            M = 4000
            q = np.full((M, K), 1.0 / K)
            for _ in range(n0):
                q = (1 - lam_i) * q + lam_i / (K - 1) * (1 - q)
                m = np.where(r.random(M) < eps, r.integers(1, K, M), 0)  # old intent = 0
                lik = np.where(np.arange(K)[None] == m[:, None], 1 - eps, eps / (K - 1))
                q = q * lik; q /= q.sum(1, keepdims=True)
                q = np.maximum(q, 1e-300); q /= q.sum(1, keepdims=True)
            q = (1 - lam_i) * q + lam_i / (K - 1) * (1 - q)
            cnt = np.zeros(M); fin = np.zeros(M, bool)
            for it in range(2000):
                Lam = np.log(q[:, 1]) - np.log(q[:, 0])
                fin |= Lam >= b
                if fin.all():
                    break
                m = np.where(r.random(M) < eps, (1 + r.integers(1, K, M)) % K, 1)  # new intent = 1
                lik = np.where(np.arange(K)[None] == m[:, None], 1 - eps, eps / (K - 1))
                qn = q * lik; qn /= qn.sum(1, keepdims=True)
                qn = np.maximum(qn, 1e-300); qn /= qn.sum(1, keepdims=True)
                q = np.where(fin[:, None], q, qn)
                cnt += ~fin
            means.append(float(cnt.mean())); ses.append(float(1.96 * cnt.std() / np.sqrt(M)))
        Lam0_lb = np.log(lam_i / ((K - 1) * (1 - lam_i))) if lam_i > 0 else None
        bound = (b - Lam0_lb + lm) / D if lam_i > 0 else None
        real[str(lam_i)] = dict(n0=n0s, mean=means, ci=ses, bound=bound)
    out['realign'] = dict(curves=real, curves_hb=real_hb, D=D, lm=lm, b=b,
                          static_pred=[(b + n0 * D) / D for n0 in n0s])
    out['calib'] = calibration_gap()
    with open(os.path.join(RES, 'theory.json'), 'w') as f:
        json.dump(out, f)
    print('theory MC done')


def gap_bound(a):
    """Worst-case gap sup_x |x - x^a| = (1 - 1/a) a^(-1/(a-1)) for a >= 1 (Theorem 2)."""
    a = np.asarray(a, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = (1 - 1 / a) * a ** (-1 / (a - 1))
    return np.where(a <= 1 + 1e-9, 0.0, v)


def calibration_gap(K=6, lam=0.03, taus=200, M=200000):
    """Theorem 2: belief that a stale intent is still in force (forgetting rate nu) versus the Monte-Carlo
    probability that the stale intent still names the objective (true volatility lam), and timeout rules."""
    rng = np.random.default_rng(5)
    r_l = 1 - K * lam / (K - 1)
    # Monte Carlo: objective starts at the intended site 0 and switches with the symmetric kernel
    th = np.zeros(M, int)
    p_mc = [1.0]
    for t in range(1, taus):
        sw = rng.random(M) < lam
        th = np.where(sw, (th + rng.integers(1, K, M)) % K, th)
        p_mc.append(float((th == 0).mean()))
    p_mc = np.array(p_mc)
    rel_mc = (p_mc - 1 / K) / (1 - 1 / K)                  # relative excess reliability, = r_l^tau in theory
    tau = np.arange(taus)
    out = dict(tau=tau.tolist(), rel_mc=rel_mc.tolist(), rel_th=(r_l ** tau).tolist(), lam=lam, K=K)
    ratios = np.logspace(-1.3, 1.3, 41)                   # nu / lam
    gaps, bounds = [], []
    for q in ratios:
        nu = q * lam
        r_n = 1 - K * nu / (K - 1)
        gaps.append(float(np.max(np.abs(r_n ** tau - rel_mc))))
        a = max(np.log(r_n) / np.log(r_l), np.log(r_l) / np.log(r_n))
        bounds.append(float(gap_bound(a)))
    out['ratio'] = ratios.tolist(); out['gap_mc'] = gaps; out['gap_bound'] = bounds
    tds = np.arange(1, 120)
    out['timeout'] = dict(td=tds.tolist(),
                          gap=[float(np.max(np.abs((tau < td).astype(float) - rel_mc))) for td in tds],
                          floor=float(r_l / (1 + r_l)))
    out['static_gap'] = float(np.max(np.abs(1.0 - rel_mc)))
    a = np.logspace(0, 2, 200)
    out['D'] = dict(a=a.tolist(), D=gap_bound(a).tolist())
    return out



def shared_outage_check(K=6, nu=0.09, phi=0.8, rho=0.5, psi=0.2, n_obs=3, q0=0.95, taus=41, runs=1000, seed=11):
    """Theorem 3 on synthetic shared outages: n_obs observed units keep the stale intent and make moves whose
    log-likelihood ratio for that commitment is uniform on [0.3, 1.5] per unit and step.  Returns the belief in the
    stale intent for the commitment-based factor (IC-AIF), the per-step rule (nu and 0) and no neighbors, with the
    bound of part (i) and the floor of part (ii)."""
    rng = np.random.default_rng(seed)
    r = 1 - K * nu / (K - 1)
    q_mc = np.zeros((runs, taus)); q_ps = np.zeros((runs, taus)); q_ps0 = np.zeros((runs, taus))
    dy_min = np.inf
    for i in range(runs):
        q = np.full(K, (1 - q0) / (K - 1)); q[0] = q0
        qp, qp0 = q.copy(), q.copy()
        b = np.full((n_obs, K), 1.0 / K)
        for t in range(taus):
            if t > 0:
                q = r * q + (1 - r) / K
                qp = r * qp + (1 - r) / K
                m = rng.uniform(0.3, 1.5, n_obs)
                lp = np.zeros((n_obs, K)); lp[:, 0] = m                    # log P(move | commitment)
                b = (1 - psi) * b + psi / (K - 1) * (1 - b)
                b = b * np.exp(lp); b /= b.sum(1, keepdims=True)
                Pm = np.exp(lp); Pm /= Pm.sum(1, keepdims=True)
                Pi = phi * Pm + (1 - phi) / (K - 1) * (1 - Pm)            # per-step likelihood of the moves given iota
                ll = np.log(Pi).sum(0)
                dy_min = min(dy_min, ll[0] - ll[1:].max())
                qp = qp * np.exp(ll - ll.max()); qp /= qp.sum()
                qp0 = qp0 * np.exp(ll - ll.max()); qp0 /= qp0.sum()
            a = rho * t
            phia = 1.0 / K + r ** a * (phi - 1.0 / K)
            L = phia * b + (1 - phia) / (K - 1) * (1 - b)
            qt = q * np.prod(L, 0) if t > 0 else q.copy(); qt /= qt.sum()
            q_mc[i, t] = qt[0]; q_ps[i, t] = qp[0]; q_ps0[i, t] = qp0[0]
    tt = np.arange(taus)
    Dl = lambda p: np.log(p * (K - 1) / (1 - p))
    q_msg = 1.0 / K + r ** tt * (q0 - 1.0 / K)
    B = Dl(q_msg) + n_obs * Dl(1.0 / K + r ** (rho * tt) * (phi - 1.0 / K))
    bound = np.exp(B) / (np.exp(B) + K - 1)
    # floor of part (ii): smallest solution in (1/K, 1) of q/(1-q) = e^dy (r q + nu/(K-1)) / (1 - r q - nu/(K-1))
    dy = 3 * np.log((phi * np.exp(0.3) + (1 - phi)) / (phi + (1 - phi) / (K - 1) * (np.exp(0.3) + K - 2)))
    g = np.linspace(1.0 / K + 1e-6, 1 - 1e-9, 200001)
    pr = r * g + nu / (K - 1)
    f = g / (1 - g) - np.exp(dy) * pr / (1 - pr)
    idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    qstar = float(g[idx[0]]) if len(idx) else float('nan')
    out = dict(tau=tt.tolist(), q_msg=q_msg.tolist(), bound=bound.tolist(),
               mc_mean=q_mc.mean(0).tolist(), mc_max=q_mc.max(0).tolist(),
               ps_mean=q_ps.mean(0).tolist(), ps_min=q_ps.min(0).tolist(), ps0_mean=q_ps0.mean(0).tolist(),
               ps0_min=q_ps0.min(0).tolist(), dy=float(dy), dy_min_obs=float(dy_min), qstar=qstar,
               floor=float(min(q0, qstar)), nu=nu, phi=phi, rho=rho, psi=psi, n_obs=n_obs, q0=q0, runs=runs)
    with open(os.path.join(RES, 'theory_shared.json'), 'w') as f_:
        json.dump(out, f_)
    return out


def theory_numbers(K=6, ps=0.7, N=4, lam=0.03, intervals=((0.01, 0.08), (0.015, 0.06), (0.03, 0.09))):
    """Numbers of Theorem 1 and Corollary 1 quoted in the text.  r_x = 1 - K x / (K - 1), kappa_x = -ln r_x."""
    r = lambda x: 1 - K * x / (K - 1)
    kap = lambda x: -np.log(r(x))
    out = {}
    # Theorem 1: break-even accuracy Psi_{N,m}(p_s) = P(Binomial(N, p_s) >= m)
    out['break_even'] = {m: sum(comb(N, j) * ps ** j * (1 - ps) ** (N - j) for j in range(m, N + 1)) for m in range(1, N + 1)}
    # holding-error bound D(xi) = 1/2 and the corresponding ratio of decay rates
    xs = np.linspace(1.0001, 50, 2000001); D = gap_bound(xs)
    xi_half = float(xs[np.argmin(np.abs(D - 0.5))]); out['xi_half'] = xi_half; out['rho_half'] = xi_half ** 2
    # forgetting rates whose holding error stays below the timeout floor at the nominal volatility
    nus = lam * np.logspace(-2, 2, 400001); nus = nus[r(nus) > 0]; a = np.maximum(kap(nus) / kap(lam), kap(lam) / kap(nus))
    floor = r(lam) / (1 + r(lam)); ok = nus[gap_bound(a) <= floor]
    out['band'] = dict(lam=lam, floor=float(floor), lo=float(ok.min() / lam), hi=float(ok.max() / lam))
    # Corollary 1: minimax forgetting rate over [lam1, lam2] and the exact worst case over the interval
    out['robust'] = []
    for l1, l2 in intervals:
        k1, k2 = kap(l1), kap(l2); kn = np.sqrt(k1 * k2)
        nu = (1 - np.exp(-kn)) * (K - 1) / K
        ls = np.linspace(l1, l2, 20001); ks = kap(ls)
        worst = float(np.max(gap_bound(np.maximum(kn / ks, ks / kn))))
        out['robust'].append(dict(lam1=l1, lam2=l2, rho=float(k2 / k1), nu_star=float(nu),
                                  bound=float(gap_bound(np.sqrt(k2 / k1))), worst=worst,
                                  timeout_floor=float(r(l1) / (1 + r(l1)))))
    with open(os.path.join(RES, 'theory_numbers.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('Theorem 1, break-even accuracy for N=%d, p_s=%g:' % (N, ps),
          ', '.join(f'm={m}: {v:.2f}' for m, v in out['break_even'].items()))
    print(f"D(xi) = 1/2 at xi = {xi_half:.3f} (ratio {xi_half ** 2:.1f}); below the timeout floor {floor:.3f} for "
          f"nu between {out['band']['lo']:.2f} and {out['band']['hi']:.1f} times lambda = {lam}")
    for d in out['robust']:
        print(f"Corollary 1, [{d['lam1']}, {d['lam2']}]: nu* = {d['nu_star']:.4f}, minimax bound {d['bound']:.3f}, "
              f"exact worst case {d['worst']:.3f}, timeouts at least {d['timeout_floor']:.3f}")
    return out


if __name__ == '__main__':
    import sys
    jobs = sys.argv[1:] or ['numbers', 'mc', 'shared']
    if 'numbers' in jobs:
        theory_numbers()
    if 'mc' in jobs:
        run()
    if 'shared' in jobs:
        shared_outage_check()
