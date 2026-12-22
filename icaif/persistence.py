"""Persistence of the leader intent in closed loop (Section 3.3 and the forgetting results of Section 5.4).

python -m icaif.persistence

For tuned IC-AIF at lambda = 0.03 and outage probabilities 0.3 and 0.6 (4 x 1000 episodes each, the seeds of the
test experiments), every step at which the link of a team goes down starts an outage. The intent held at that step is
the intent of the step before. For each age tau, the script counts how often the current intent of the leader and the
current target still equal the held intent, among the missions still running, and fits the decay of both over ages 0 to 10
as a rate in units of lambda (Lemma 2(ii) gives the rate lambda for the target without this selection).
Results: results/persistence.json and results/persistence.npz.
"""
import os, json
import numpy as np
from .sim import World, run_batch
from .scenario import make, tuned
from .experiments import _seed, env_seedkey, RES

TAU = 30


def curves(tr):
    iota, theta, link, act = tr['iota'], tr['theta'], tr['link'], tr['active']      # (T,B), (T,B), (T,B,U), (T,B)
    T, B, U = link.shape
    kept = np.zeros(TAU + 1); tgt = np.zeros(TAU + 1); n = np.zeros(TAU + 1); unc = np.zeros(TAU + 1); nu = np.zeros(TAU + 1)
    start = link[:-1] & ~link[1:] & act[1:, :, None]                               # (T-1,B,U): outage starts at t0 = t+1
    for t in range(T - 1):
        held = iota[t]                                                             # intent of the step before t0
        m0 = start[t].sum(1)                                                       # starts per episode at t0
        for tau in range(TAU + 1):
            tt = t + 1 + tau
            if tt >= T:
                break
            w = m0 * act[tt]
            n[tau] += w.sum(); kept[tau] += (w * (iota[tt] == held)).sum(); tgt[tau] += (w * (theta[tt] == held)).sum()
    for t in range(T):
        for tau in range(TAU + 1):
            tt = t + tau
            if tt >= T:
                break
            w = act[t] & act[tt]
            nu[tau] += w.sum(); unc[tau] += (w & (iota[tt] == iota[t])).sum()
    return kept, tgt, n, unc, nu


def fit_rate(p, K=6, lo=0, hi=10):
    """Decay factor r of p(tau) - 1/K = c r^tau, by least squares on the log over lo <= tau <= hi."""
    x = np.arange(lo, hi + 1); y = np.log(np.clip(p[lo:hi + 1] - 1.0 / K, 1e-9, None))
    return float(np.exp(np.polyfit(x, y, 1)[0]))


def main(B=1000, nseeds=4, lam=0.03):
    K = 6; r_lam = 1 - K * lam / (K - 1)
    out, arrays = {}, {}
    for po in (0.3, 0.6):
        kw = dict(tuned('IC-AIF'), lam=lam, p_out=po)
        cfg = make(**kw); W = World(cfg)
        S = [np.zeros(TAU + 1) for _ in range(5)]
        for s in range(nseeds):
            o = run_batch(cfg, 'icaif', B=B, seed=_seed(env_seedkey(kw), s), world=W, trace=True)
            for a, b in zip(S, curves(o['trace'])):
                a += b
        kept, tgt, n, unc, nu = S
        p_int, p_tgt, p_unc = kept / n, tgt / n, unc / nu
        r_int, r_tgt = fit_rate(p_int), fit_rate(p_tgt)
        lam_of = lambda r: (1 - r) * (K - 1) / K
        out[str(po)] = dict(starts=int(n[0]), p_int={t: round(float(p_int[t]), 3) for t in (0, 5, 10, 20)},
                            intent_rate_over_lam=round(lam_of(r_int) / lam, 2),
                            p_tgt={t: round(float(p_tgt[t]), 3) for t in (0, 5, 10, 20)},
                            target_rate_over_lam=round(lam_of(r_tgt) / lam, 2), r_lambda=round(r_lam, 4))
        arrays.update({f'p_int_{po}': p_int, f'p_tgt_{po}': p_tgt, f'n_{po}': n, f'p_unc_{po}': p_unc})
        print(po, json.dumps(out[str(po)]), flush=True)
    json.dump(out, open(os.path.join(RES, 'persistence.json'), 'w'), indent=1)
    np.savez(os.path.join(RES, 'persistence.npz'), **arrays)


if __name__ == '__main__':
    main()
