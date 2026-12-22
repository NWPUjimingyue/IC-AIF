"""Distributed decision layer: the commander, every unit and the world run as separate operating-system processes
that exchange JSON datagrams over UDP sockets.

  python -m cosim.nodes commander <controller> <cond> <seed> <port0>     commander process (icaif.agents.Commander)
  python -m cosim.nodes unit <controller> <cond> <seed> <port0> <u>      unit process u   (icaif.agents.Unit)
  run_world(...)                                                         world process: ground truth and sensing
                                                                         (icaif.agents.Truth), Gilbert-Elliott link
                                                                         emulator and the PyBullet physical layer

Message flow of one decision step t (every datagram carries t; requests are re-sent after a timeout and replies are
cached by (kind, t), so a lost or duplicated datagram never changes the outcome):
  world -> unit u      'obs'    raw detections, own platform cells, threat sensing, link state, observed neighbours
  unit u -> world      'rep'    uplink report or null; the world forwards it only if the link of u is up
  world -> commander   'up'     forwarded reports, ISR, link states, fleet picture
  commander -> world   'cmd'    downlink messages per unit
  world -> unit u      'down'   message of u if its link is up (corrupted with probability eps_m), otherwise null
  unit u -> world      'cells'  commanded cells of the three platforms of u
The world advances the physics once the commanded cells of all units have arrived, so the outcome does not depend
on the computational load.  Timing effects are emulated in simulated time (one decision step = 2.5 s): every
datagram on a command link (downlink intent, uplink report) is delayed by 0.1 s plus an exponential time with mean
0.4 s, and a datagram that misses the 1 s deadline of its step is delivered at the next step (a newer downlink
message supersedes a delayed one); each unit misses the deadline of a decision step with probability 0.05, in which
case its platforms hold their previous waypoints for that step.
"""
import os, sys, json, time, socket, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from icaif.sim import World  # noqa: E402
from icaif.agents import Truth, Commander, Unit  # noqa: E402
from icaif.scenario import make, tuned  # noqa: E402

CONTROLLERS = {'IC-AIF': 'icaif', 'Directive': 'dc', 'Directive-FB': 'dcfb', 'C-POMDP': 'cpomdp',
               'C-POMDP-FB': 'cpomdp', 'Fusion': 'fusion'}
CONDS = {'blackout': dict(lam=0.0, lam_model=0.03, p_out=0.0, fixed_theta0=2, fixed_prior_mode=2, forced_relocation_t=16,
                          forced_relocation_site=3, blackout=(14, 34), forced_threat_t=8),
         'nominal': dict(lam=0.03, p_out=0.3),
         'severe': dict(lam=0.03, p_out=0.6)}
HOST = '127.0.0.1'
LATENCY = dict(base=0.1, mean=0.4, deadline=1.0, p_miss=0.05)


def cfg_of(ctrl, cond):
    return make(**CONDS[cond], **tuned(ctrl))


class Endpoint:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind((HOST, port))
        self.port = port
        self.nbytes = 0
        self.ndgram = 0

    def send(self, port, d):
        b = json.dumps(d, separators=(',', ':')).encode()
        self.sock.sendto(b, (HOST, port))
        self.nbytes += len(b); self.ndgram += 1

    def recv(self, timeout):
        self.sock.settimeout(timeout)
        try:
            b, _ = self.sock.recvfrom(1 << 16)
        except socket.timeout:
            return None
        return json.loads(b.decode())

    def close(self):
        self.sock.close()


# ---------------------------------------------------------------------------------------------- agent processes
def run_agent(role, ctrl, cond, seed, port0, u=None):
    cfg = cfg_of(ctrl, cond)
    W = World(cfg)
    method = CONTROLLERS[ctrl]
    me = port0 + 1 if role == 'commander' else port0 + 2 + u
    ep = Endpoint(me)
    world = port0
    ep.send(world, dict(kind='hello', role=role, u=u))
    agent, cache = None, {}
    while True:
        d = ep.recv(120.0)
        if d is None or d['kind'] == 'stop':
            break
        key = (d['kind'], d['t'])
        if key in cache:                      # duplicated request: re-send the cached reply
            ep.send(world, cache[key])
            continue
        t = d['t']
        if role == 'commander':
            if agent is None:
                agent = Commander(cfg, W, method, d['prior_mode'])
            out = agent.step(t, d['reports'], d['isr'], np.array(d['link'], bool), d['cells'], d['alive'])
            rep = dict(kind='cmd', t=t, msgs=out, iota=agent.iota, b=agent.b.tolist())
        else:
            if agent is None:
                agent = Unit(cfg, W, method, u, d['prior_mode'], seed * 31 + u + 1)
            if d['kind'] == 'obs':
                rep = dict(kind='rep', t=t, u=u, msg=agent.on_obs(t, d['obs']))
            else:
                cells = agent.on_intent(t, d['msg'])
                rep = dict(kind='cells', t=t, u=u, cells=cells, k=agent.k, q=agent.q.tolist(), b=agent.b.tolist())
        cache[key] = rep
        if len(cache) > 8:
            cache.pop(next(iter(cache)))
        ep.send(world, rep)
    ep.close()


# ---------------------------------------------------------------------------------------------- world process
def run_world(ctrl, cond, seed, out, port0, physics=True, wind=3.0):
    cfg = cfg_of(ctrl, cond)
    W = World(cfg)
    U = cfg.U
    ep = Endpoint(port0)
    py = sys.executable
    env = dict(os.environ)
    procs = [subprocess.Popen([py, '-m', 'cosim.nodes', 'commander', ctrl, cond, str(seed), str(port0)],
                              cwd=os.path.dirname(HERE), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    for u in range(U):
        procs.append(subprocess.Popen([py, '-m', 'cosim.nodes', 'unit', ctrl, cond, str(seed), str(port0), str(u)],
                                      cwd=os.path.dirname(HERE), env=env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL))
    pids = {}
    t0 = time.time()
    while len(pids) < U + 1:                  # discovery: every agent announces itself
        d = ep.recv(1.0)
        if d is not None and d['kind'] == 'hello':
            pids[(d['role'], d['u'])] = True
        if time.time() - t0 > 60:
            raise TimeoutError('agents did not start')
    port_c = port0 + 1
    port_u = [port0 + 2 + u for u in range(U)]
    buf = {}
    resends = [0]

    def exchange(reqs, want, what, timeout=3.0):
        """Send requests [(port, msg)], wait for replies keyed by (kind, t, u); re-send missing requests."""
        for p, m in reqs:
            ep.send(p, m)
        tries = 0
        t_last = time.time()
        while not all(k in buf for k in want):
            d = ep.recv(0.2)
            if d is not None and d['kind'] != 'hello':
                buf[(d['kind'], d['t'], d.get('u'))] = d
            if time.time() - t_last > timeout:
                tries += 1; t_last = time.time()
                if tries > 10:
                    raise TimeoutError('distributed layer stalled: ' + what)
                for (p, m), k in zip(reqs, want):
                    if k not in buf:
                        ep.send(p, m); resends[0] += 1
        return [buf.pop(k) for k in want]

    tr = Truth(cfg, W, seed)
    phys = None
    if physics:
        from cosim.pbphys import PbPhysics
        phys = PbPhysics(U, cfg.P, wind=wind, seed=seed)
        phys.reset(W, tr.pos.copy())
    log = dict(theta=[], iota=[], link=[], k=[], q=[], b=[], cells=[], alive=[], bc=[])
    lat = []
    timing = os.environ.get('ICAIF_SYNC', '0') != '1'
    trng = np.random.default_rng(seed + 7919)
    late_down = [None] * U                    # downlink messages in flight to the next step
    late_up = [None] * U
    n_late_down = n_late_up = n_miss = 0

    def delayed():
        return timing and (LATENCY['base'] + trng.exponential(LATENCY['mean']) > LATENCY['deadline'])

    def merge(a, b):
        if a is None:
            return b
        if b is None:
            return a
        m = dict(a)
        if b.get('ll') is not None:
            m['ll'] = (np.asarray(a.get('ll', np.zeros(len(b['ll'])))) + np.asarray(b['ll'])).tolist()
        if b.get('threat', 0):
            m['threat'] = b['threat']
        return m
    t_wall = time.time()
    for t in range(cfg.T):
        tr.env_step(t)
        obs = tr.observations()
        ts = time.time()
        reps = exchange([(port_u[u], dict(kind='obs', t=t, prior_mode=tr.prior_mode, obs=obs[u])) for u in range(U)],
                        [('rep', t, u) for u in range(U)], f'reports t={t}')
        reports = []
        for u in range(U):
            r = reps[u]['msg'] if tr.link[u] else None                   # link emulator (uplink)
            tr.msgs_up += r is not None
            now, late_up[u] = late_up[u], None
            if r is not None and delayed():
                late_up[u] = r; r = None; n_late_up += 1
            reports.append(merge(now, r))
        c, = exchange([(port_c, dict(kind='up', t=t, prior_mode=tr.prior_mode, reports=reports, isr=tr.isr(t),
                                     link=tr.link.tolist(), cells=tr.pos.tolist(), alive=tr.alive.tolist()))],
                      [('cmd', t, None)], f'commander t={t}')
        downs = []
        for u in range(U):
            msg = c['msgs'][u] if (tr.link[u] or t == 0) else None       # link emulator (downlink)
            tr.msgs_down += msg is not None
            msg = tr.channel(msg)
            prev, late_down[u] = late_down[u], None
            if msg is not None and t > 0 and delayed():
                late_down[u] = msg; msg = None; n_late_down += 1
            if msg is None:
                msg = prev                                               # a delayed message arrives one step late
            downs.append((port_u[u], dict(kind='down', t=t, msg=msg)))
        cl = exchange(downs, [('cells', t, u) for u in range(U)], f'cells t={t}')
        lat.append(time.time() - ts)
        P_ = cfg.P
        cells = []
        for u in range(U):
            if timing and t > 0 and trng.random() < LATENCY['p_miss']:   # missed decision deadline: hold waypoints
                cells += tr.pos[u * P_:(u + 1) * P_].tolist(); n_miss += 1
            else:
                cells += cl[u]['cells']
        log['theta'].append(tr.theta); log['iota'].append(c['iota']); log['link'].append(tr.link.tolist())
        log['k'].append([x['k'] for x in cl]); log['q'].append([x['q'] for x in cl]); log['b'].append([x['b'] for x in cl])
        log['bc'].append(c['b'])
        tr.move(t, cells, phys)
        log['cells'].append(tr.pos.tolist()); log['alive'].append(tr.alive.tolist())
        if tr.done:
            break
    wall = time.time() - t_wall
    for p in [port_c] + port_u:
        for _ in range(3):
            ep.send(p, dict(kind='stop', t=-1))
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    res = dict(controller=ctrl, cond=cond, seed=seed, success=float(tr.done), t_succ=int(tr.t_succ),
               msgs=int(tr.msgs_up + tr.msgs_down), msgs_up=int(tr.msgs_up), msgs_down=int(tr.msgs_down),
               roe=float(tr.roe_viol), losses=float(cfg.U * cfg.P - tr.alive.sum()), threat_steps=float(tr.threat_steps),
               lat_ms_mean=float(1e3 * np.mean(lat)), lat_ms_p95=float(1e3 * np.percentile(lat, 95)),
               datagrams=int(ep.ndgram), bytes=int(ep.nbytes), resends=int(resends[0]), wall=wall, processes=U + 2,
               late_down=int(n_late_down), late_up=int(n_late_up), missed=int(n_miss), timing=bool(timing))
    arr = {k: np.array(v) for k, v in log.items()}
    if phys is not None:
        te = np.array(phys.track_err) if phys.track_err else np.zeros((0, cfg.U * cfg.P))
        res.update(track_rmse=float(np.sqrt(np.nanmean(te ** 2))) if te.size else float('nan'),
                   track_med=float(np.nanmedian(te)) if te.size else float('nan'),
                   track_p95=float(np.nanpercentile(te, 95)) if te.size else float('nan'),
                   far_frac=float(np.nanmean(te > 3.0)) if te.size else float('nan'),
                   min_sep=float(phys.min_sep), incursion=int(phys.incursion), nogo_ticks=int(phys.nogo_ticks),
                   roe_ticks=int(phys.roe_ticks), sim_time=float(phys.simt - phys.t_mission0))
        arr.update(log_t=np.array(phys.log['t']), log_pos=np.array(phys.log['pos']), log_ref=np.array(phys.log['ref']),
                   log_phase=np.array(phys.log['phase']), track_err=te)
        phys.close()
    ep.close()
    if out:
        np.savez_compressed(out, threat_loc=tr.threat_loc, threat_time=tr.threat_time, res=json.dumps(res), **arr)
    return res


if __name__ == '__main__':
    role = sys.argv[1]
    if role in ('commander', 'unit'):
        run_agent(role, sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]),
                  int(sys.argv[6]) if role == 'unit' else None)
    elif role == 'world':
        r = run_world(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]),
                      physics=os.environ.get('ICAIF_NOPHYS', '0') != '1')
        print(json.dumps(r), flush=True)
