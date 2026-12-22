"""Success rates of the per-agent implementation and of the vectorised simulator over many episodes."""
import sys, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from icaif.sim import World, run_batch
from icaif.agents import run_inprocess
from icaif.scenario import make, tuned
W = World(make())
for name, m in [('Fusion', 'fusion'), ('C-POMDP-FB', 'cpomdp')]:
    cfg = make(**dict(tuned(name), p_out=0.6))
    r = np.array([run_inprocess(cfg, W, m, 20000 + s)['success'] * 1.0 for s in range(2000)])
    o = run_batch(cfg, m, B=8000, seed=4242, world=W)
    sb = o['success']
    print(name, r.mean(), sb.mean(), 1.96 * np.sqrt(r.var() / len(r) + sb.var() / len(sb)), flush=True)
