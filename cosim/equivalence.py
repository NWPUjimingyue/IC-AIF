"""Check that the distributed implementation without physics and without timing emulation reproduces the in-process
agents exactly (ICAIF_NOPHYS=1, ICAIF_SYNC=1)."""
import os, sys, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from cosim.nodes import cfg_of, CONTROLLERS
from icaif.agents import run_inprocess
from icaif.sim import World
env = dict(os.environ, ICAIF_NOPHYS='1', ICAIF_SYNC='1')
rows = []
for c in ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB']:
    for cond in ['blackout', 'nominal', 'severe']:
        for seed in range(5):
            p = subprocess.run([sys.executable, '-m', 'cosim.nodes', 'world', c, cond, str(seed + 500), '', str(24000)],
                               cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)
            r = json.loads([l for l in p.stdout.splitlines() if l.startswith('{')][-1])
            cfg = cfg_of(c, cond)
            ref = run_inprocess(cfg, World(cfg), CONTROLLERS[c], seed + 500)
            same = (r['success'] == ref['success'] and r['t_succ'] == ref['t_succ'] and r['msgs'] == ref['msgs'])
            rows.append(dict(controller=c, cond=cond, seed=seed + 500, same=bool(same)))
            print(c, cond, seed, same, flush=True)
json.dump(dict(rows=rows, identical=sum(r['same'] for r in rows), total=len(rows)),
          open(os.path.join(ROOT, 'results', 'cosim_equivalence.json'), 'w'))
