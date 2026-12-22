"""Per-agent implementation (icaif.agents) against the vectorised simulator on the same seeds.

    python -m icaif.check_agents <episodes>
"""
import sys, time, json, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icaif.sim import World, run_batch
from icaif.agents import run_inprocess
from icaif.scenario import make, tuned
W = World(make())
n = int(sys.argv[1])
out = []
for name, m in [('IC-AIF', 'icaif'), ('Fusion', 'fusion'), ('Directive-FB', 'dcfb'), ('C-POMDP-FB', 'cpomdp')]:
    kw = tuned(name)
    for env in (dict(p_out=0.3), dict(p_out=0.6), dict(p_out=0.6, link_common=True)):
        cfg = make(**dict(kw, **env))
        t0 = time.time()
        r = [run_inprocess(cfg, W, m, 5000 + s) for s in range(n)]
        dt = (time.time() - t0) / n
        sa = np.array([x['success'] * (x['roe'] == 0) for x in r])
        o = run_batch(cfg, m, B=4000, seed=77, world=W)
        sb = o['success'] * (o['roe_viol'] == 0)
        hw = 1.96 * np.sqrt(sa.var() / n + sb.var() / len(sb))
        line = dict(name=name, env=env, agents=float(sa.mean()), vec=float(sb.mean()), hw=float(hw), ms=dt * 1e3)
        out.append(line); print(line, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'agents_check.json'), 'w'))
