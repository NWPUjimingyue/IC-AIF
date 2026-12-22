"""Campaign of the distributed co-simulation.

  python -m cosim.campaign <worker_id> <controllers,comma-separated> <cond:seed0:seed1> [...]

Every episode runs in a fresh world process (python -m cosim.nodes world ...), which starts the commander and the
four unit processes.  Results: results/cosim/<cond>_<controller>_<seed>.npz and results/cosim/campaign_w<id>.jsonl.
The decision-layer reference on the same seeds (all agents in one process, no physics) is stored alongside.
"""
import os, sys, json, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results', os.environ.get('ICAIF_COSIM_OUT', 'cosim'))
os.makedirs(RES, exist_ok=True)


def main():
    wid = int(sys.argv[1])
    ctrls = sys.argv[2].split(',')
    jobs = []
    for spec in sys.argv[3:]:
        cond, s0, s1 = spec.split(':')
        for seed in range(int(s0), int(s1)):
            for c in ctrls:
                jobs.append((cond, seed, c))
    log = open(os.path.join(RES, f'campaign_w{wid}.jsonl'), 'a')
    sys.path.insert(0, ROOT)
    from cosim.nodes import cfg_of, CONTROLLERS
    from icaif.agents import run_inprocess
    from icaif.sim import World
    for k, (cond, seed, c) in enumerate(jobs):
        out = os.path.join(RES, f'{cond}_{c}_{seed}.npz')
        if os.path.exists(out):
            continue
        port0 = 22000 + 100 * wid + 10 * (k % 5)
        ok = False
        for attempt in range(2):
            try:
                p = subprocess.run([sys.executable, '-m', 'cosim.nodes', 'world', c, cond, str(seed), out, str(port0)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=1800)
                line = [l for l in p.stdout.splitlines() if l.startswith('{')]
                ok = p.returncode == 0 and bool(line)
                tail = (p.stdout + p.stderr)[-800:]
            except subprocess.TimeoutExpired:
                ok, line, tail = False, [], 'timeout'
            if ok:
                r = json.loads(line[-1])
                cfg = cfg_of(c, cond)
                ref = run_inprocess(cfg, World(cfg), CONTROLLERS[c], seed)
                r['ref'] = ref
                log.write(json.dumps(r) + '\n'); log.flush()
                break
            log.write(json.dumps(dict(error=True, cond=cond, seed=seed, controller=c, attempt=attempt, tail=tail)) + '\n')
            log.flush()
            subprocess.run(['pkill', '-f', f'cosim.nodes (commander|unit) {c} {cond} {seed} {port0}'])
            time.sleep(2)
    print('worker', wid, 'done', flush=True)


if __name__ == '__main__':
    main()
