"""
Vectorised simulator for mission-command active inference (IC-AIF).

Three echelons:
  commander (task-group level)  ->  units (action groups)  ->  platforms (ships / UAVs)

The commander broadcasts an *intent* I = (C^I, K, gamma): a prior preference over
end-states (objective sites), a constraint set (ROE no-go zone, known threat zones)
and a precision gamma with which subordinates weight that preference.

All quantities are vectorised over a batch of B independent episodes.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

EPS = 1e-12


@dataclass(frozen=True)
class Config:
    # ---------------- world ----------------
    G: int = 24
    K: int = 4
    U: int = 4
    P: int = 3
    m_success: int = 7
    T: int = 70
    sites: tuple = ((3, 19), (10, 22), (18, 20), (21, 11))
    unit_starts: tuple = ((3, 1), (9, 1), (15, 1), (21, 1))
    obstacles: tuple = ((6, 8, 7, 9), (13, 15, 15, 17), (11, 13, 4, 5), (18, 19, 5, 7))
    obst_cells: tuple = ()      # additional obstacle cells (irregular coastlines, e.g. AIS-derived harbour)
    roe: tuple = ((6, 17, 12, 13),)
    threat_centers: tuple = ((5, 11), (10, 9), (16, 10), (14, 19))
    threat_radius: int = 2
    threat_t: tuple = (6, 18)
    p_kill: float = 0.25
    R_s: int = 2          # site-sensor radius (Chebyshev)
    R_obs: int = 4        # neighbour-observation radius (ToM)
    p_tp: float = 0.75
    p_fp: float = 0.20
    lam: float = 0.02     # environmental volatility (objective relocation hazard)
    p_isr: float = 0.25
    rho_isr: float = 0.55
    p_isr_threat: float = 0.15
    prior_acc: float = 0.70
    prior_peak: float = 0.55
    # ---------------- comms ----------------
    p_out: float = 0.2    # stationary outage probability of commander-unit links
    out_len: float = 10.0 # mean outage duration (steps)
    out_len_true: float = -1.0  # >0: true mean outage duration of the links when it differs from the assumed out_len
    eps_msg: float = 0.05 # message corruption probability
    heartbeat: int = 5
    h_cmd: float = 0.15   # commander hysteresis for re-issuing intent
    # ---------------- agents ----------------
    gamma: float = 1.0
    eps_I: float = 0.05
    alpha: float = 0.04   # goal-shaping weight (nats / step)
    eta: float = 1.0      # epistemic weight
    n_v: int = 3
    zeta: float = 0.5     # habit (commitment) prior
    kappa: float = 1e4    # constraint precision (hard ~ 1e4)
    lam_int_extra: float = 0.01
    lam_int_override: float = -1.0
    gamma_mode: str = 'fixed'      # 'fixed' | 'calibrated'
    premium: float = 1.5           # consistency premium c used by the calibrated rule
    gamma_max: float = 8.0
    out_ema: float = 0.05          # EMA rate of the commander's outage estimate
    dc_report_period: int = 5
    cpomdp_dist: float = 0.01
    cpomdp_hyst: float = 0.05
    beta_tom: float = 2.0
    c_follow: float = 0.6
    report: str = 'cusum'   # 'none' | 'periodic' | 'cusum'
    report_period: int = 1
    h_report: float = 2.0
    use_tom: bool = True
    nb_mode: str = 'filter'        # evidence from neighbours: 'filter' (commitment filter) | 'step' (per-step accumulation)
    psi_nb: float = 0.1            # switching hazard of the commitment of an observed unit
    rho_link: float = 1.0          # assumed staleness of observed units relative to the own outage (0: fresh, 1: as stale)
    nb_common: bool = False        # neighbour factor: exact common-cause form (all observed units hold one stale intent)
    static_intent: bool = False
    constraints_in_intent: bool = True
    epistemic: bool = True
    drop_age: int = -1             # timeout rule: ignore the intent once the last message is older than this (-1: off)
    intent_reset: bool = False     # latest-message rule: a received message replaces the intent belief
    # ---------------- additional baselines ----------------
    fb_steps: int = 3              # Directive with fallback: act on local belief after this many steps of outage
    cp_fb: bool = False            # C-POMDP with the same fallback rule for cut-off units
    fuse_w: float = 0.5            # discounted Bayesian fusion: weight of the (propagated) commander belief
    fuse_lam_extra: float = 0.0    # discounted fusion: discount rate of the received belief = assumed volatility + offset
    et_report: bool = False        # baselines use the same CUSUM (event-triggered) uplink rule as IC-AIF
    hrl_feats: int = 8             # 8: original manager features; 11: adds local-belief and outage features
    # ---------------- model mismatch (agents' assumptions vs. the true world) ----------------
    lam_model: float = -1.0        # volatility assumed by all agents (-1: equal to the true lam)
    p_tp_model: float = -1.0       # sensor model assumed by all agents (-1: true value)
    p_fp_model: float = -1.0
    kernel: str = 'uniform'        # true relocation kernel: 'uniform' | 'local' | 'bursty'
    kernel_len: float = 6.0        # length scale (cells) of the 'local' kernel
    burst_hi: float = 0.06         # 'bursty': hazard alternates between 0 and burst_hi
    burst_sw: float = 0.05         # 'bursty': regime switching probability per step
    link_common: bool = False      # all commander-unit links share one Gilbert-Elliott state (relay jamming)
    link_trace: int = 0            # >0: replay measured link states of UAV flights at this height (m), see linktrace.py
    link_thr: float = -15.0        # RSRQ threshold (dB) below which a measured link counts as down
    # ---------------- scripted events ----------------
    forced_relocation_t: int = -1
    forced_relocation_site: int = -1
    forced_threat_t: int = -1
    blackout: tuple = ()      # (t0, t1): all commander links down in [t0, t1)
    fixed_theta0: int = -1
    fixed_prior_mode: int = -1


def hb(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


class World:
    """Static geometry + pre-computed goal-shaped cost-to-go maps."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        G = cfg.G
        n = G * G
        self.n = n
        xs = np.arange(n) % G
        ys = np.arange(n) // G
        self.xs, self.ys = xs, ys

        def rects(rs):
            m = np.zeros(n, bool)
            for (x0, x1, y0, y1) in rs:
                m |= (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
            return m

        self.obst = rects(cfg.obstacles)
        if cfg.obst_cells:
            self.obst[np.array(cfg.obst_cells, int)] = True
        self.roe = rects(cfg.roe) & ~self.obst
        J = len(cfg.threat_centers)
        self.J = J
        self.threat = np.zeros((J, n), bool)
        for j, (cx, cy) in enumerate(cfg.threat_centers):
            self.threat[j] = (np.maximum(abs(xs - cx), abs(ys - cy)) <= cfg.threat_radius) & ~self.obst
        self.site_cells = np.array([y * G + x for (x, y) in cfg.sites])
        sx = np.array([x for (x, y) in cfg.sites])
        sy = np.array([y for (x, y) in cfg.sites])
        self.site_dist = np.hypot(sx[:, None] - sx[None], sy[:, None] - sy[None])      # (K,K) Euclidean
        self.cheb_site = np.maximum(abs(xs[:, None] - sx[None]), abs(ys[:, None] - sy[None]))  # (n,K)
        # neighbour table (9 moves incl. stay)
        nbr = np.zeros((n, 9), int)
        a = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = xs + dx, ys + dy
                ok = (nx >= 0) & (nx < G) & (ny >= 0) & (ny < G)
                c = np.where(ok, ny * G + nx, np.arange(n))
                c = np.where(self.obst[c], np.arange(n), c)
                nbr[:, a] = c
                a += 1
        self.nbr = nbr
        self.build_maps(cfg.kappa)

    def build_maps(self, kappa):
        cfg = self.cfg
        n, J, K = self.n, self.J, cfg.K
        rows, cols = [], []
        for a in range(9):
            if a == 4:
                continue
            c = self.nbr[:, a]
            ok = (c != np.arange(n)) & ~self.obst
            rows.append(np.arange(n)[ok])
            cols.append(c[ok])
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        D = np.zeros((2, J + 1, K, n))
        C = np.zeros((2, J + 1, n))
        for rk in range(2):
            for tk in range(J + 1):
                cons = np.zeros(n, bool)
                if rk:
                    cons |= self.roe
                if tk > 0:
                    cons |= self.threat[tk - 1]
                cost = 1.0 + kappa * cons
                # reversed graph: edge a->b costs cost(a)
                W = coo_matrix((cost[rows], (rows, cols)), shape=(n, n)).tocsr()
                d = dijkstra(W, directed=True, indices=self.site_cells)
                d[~np.isfinite(d)] = 1e6
                D[rk, tk] = d
                C[rk, tk] = cost
        self.D = D
        self.C = C
        self.kappa = kappa


def _normalize(p, axis=-1, floor=0.0):
    if floor > 0:
        p = np.maximum(p, floor)
    return p / p.sum(axis=axis, keepdims=True)


def _lognorm_update(p, ll, floor=1e-9):
    ll = ll - ll.max(axis=-1, keepdims=True)
    q = p * np.exp(ll)
    return _normalize(q, floor=floor)


def init_hrl_weights(nf=8):
    # features: [is_order, is_order*age, pos_evidence, neg_evidence, dist, is_current,
    #            is_order*neg_evidence, is_order*link_down,
    #            (nf=11) is_local_map, is_local_map*outage_run, is_order*outage_run,
    #            (nf=14) is_local_map*outage_run*margin, is_order*outage_run*margin, is_neighbour_map*outage_run]
    w = np.array([1.0, -0.5, 1.0, -1.0, -1.0, 0.5, 0.0, 0.0])
    return np.concatenate([w, np.zeros(nf - 8)])


def run_batch(cfg: Config, method: str = 'icaif', B: int = 200, seed: int = 0,
              world: World | None = None, trace: bool = False,
              hrl_w: np.ndarray | None = None, hrl_train: bool = False, physics=None,
              theta_seq: np.ndarray | None = None, B_model: np.ndarray | None = None):
    """Simulate B episodes.  Returns a dict of per-episode metrics (and traces)."""
    rng = np.random.default_rng(seed)
    W = world if world is not None else World(cfg)
    if abs(W.kappa - cfg.kappa) > 1e-9:
        W.build_maps(cfg.kappa)
    G, K, U, P, T = cfg.G, cfg.K, cfg.U, cfg.P, cfg.T
    N = U * P
    J = W.J
    unit_of = np.repeat(np.arange(U), P)
    arK = np.arange(K)
    bidx = np.arange(B)

    # ---------- initial state ----------
    pos = np.zeros((B, N), int)
    for u, (x, y) in enumerate(cfg.unit_starts):
        for p in range(P):
            pos[:, u * P + p] = y * G + (x - 1 + p)
    prev_pos = pos.copy()
    alive = np.ones((B, N), bool)
    theta = rng.integers(0, K, B) if cfg.fixed_theta0 < 0 else np.full(B, cfg.fixed_theta0)
    if theta_seq is not None:        # replayed (e.g. real AIS) objective sequence, shape (B, >=T)
        theta = theta_seq[:, 0].astype(int).copy()

    lam_m = cfg.lam if cfg.lam_model < 0 else cfg.lam_model          # volatility assumed by the agents
    ptp_m = cfg.p_tp if cfg.p_tp_model < 0 else cfg.p_tp_model        # sensor model assumed by the agents
    pfp_m = cfg.p_fp if cfg.p_fp_model < 0 else cfg.p_fp_model

    def predict(b):                  # one-step prediction of a belief over the objective (agents' model)
        if B_model is not None:
            return b @ B_model
        return (1 - lam_m) * b + lam_m / (K - 1) * (1 - b)
    # true relocation kernel (rows: from, cols: to), used only by the world
    if cfg.kernel == 'local':
        Kl = np.exp(-W.site_dist / cfg.kernel_len)
        np.fill_diagonal(Kl, 0.0)
        Kl /= Kl.sum(1, keepdims=True)
        Kcdf = Kl.cumsum(1)
    burst = (rng.random(B) < 0.5) if cfg.kernel == 'bursty' else np.zeros(B, bool)
    # commander prior (intelligence estimate)
    if cfg.fixed_prior_mode >= 0:
        mode = np.full(B, cfg.fixed_prior_mode)
    else:
        correct = rng.random(B) < cfg.prior_acc
        other = (theta + rng.integers(1, K, B)) % K
        mode = np.where(correct, theta, other)
    b_cmd = np.full((B, K), (1 - cfg.prior_peak) / (K - 1))
    b_cmd[bidx, mode] = cfg.prior_peak
    iota = mode.copy()
    cmd_knows_threat = np.zeros(B, bool)

    threat_loc = rng.integers(0, J, B)
    if cfg.forced_threat_t >= 0:
        threat_time = np.full(B, cfg.forced_threat_t)
    else:
        threat_time = rng.integers(cfg.threat_t[0], cfg.threat_t[1] + 1, B)
    threat_active = np.zeros(B, bool)

    # links (commander <-> unit), Gilbert-Elliott
    p_rec = 1.0 / (cfg.out_len_true if cfg.out_len_true > 0 else cfg.out_len)
    p_fail = p_rec * cfg.p_out / max(1e-9, 1 - cfg.p_out)
    link = np.ones((B, U), bool)
    if cfg.link_trace:
        try:
            from .linktrace import windows
        except ImportError:
            from linktrace import windows
        link_tr = windows(cfg.link_trace, B, U, T, cfg.link_common, seed, thr=cfg.link_thr)

    # unit beliefs
    b_unit = np.full((B, U, K), 1.0 / K)
    q_int = np.full((B, U, K), 1.0 / K)
    k_unit = np.repeat(mode[:, None], U, 1)
    order = k_unit.copy()            # last order (dc/hrl/cpomdp)
    order_age = np.zeros((B, U))
    roe_known = np.zeros((B, U), int)
    thr_known = np.zeros((B, U), int)        # 0 none, j+1 threat j
    thr_self = np.zeros((B, U), bool)        # learnt by own sensing
    pending_threat_report = np.zeros((B, U), bool)
    acc_ll = np.zeros((B, U, K))
    cusum = np.zeros((B, U))
    last_sent_iota = np.full((B, U), -1)
    last_sent_t = np.full((B, U), -100)
    sent_threat = np.zeros((B, U), bool)
    pos_cnt = np.zeros((B, U, K))
    neg_cnt = np.zeros((B, U, K))
    gamma_u = np.full((B, U), cfg.gamma)
    pout_hat = np.full(B, 0.0)
    gamma_sent_sum = np.zeros(B)
    w = hrl_w if hrl_w is not None else init_hrl_weights(cfg.hrl_feats)
    nf = len(w)
    hrl_grad = np.zeros((B, nf))
    bc_recv = np.full((B, U, K), 1.0 / K)      # fusion baseline: last received commander belief (propagated)
    b_nb = np.full((B, U, U, K), 1.0 / K)      # commitment filter: belief of unit u about the commitment of unit v
    selfmask = np.eye(U, dtype=bool)[None, :, :, None]
    q_dec = np.full((B, U, K), 1.0 / K)        # intent belief used in the decision (with evidence from neighbours)
    msg_age = np.zeros((B, U))                 # steps since the last received downlink message

    lam_int = 0.0 if cfg.static_intent else lam_m + cfg.lam_int_extra
    lam_f = lam_m + cfg.fuse_lam_extra

    def predict_f(b):                # propagation of the received commander belief (fusion baseline)
        return (1 - lam_f) * b + lam_f / (K - 1) * (1 - b)
    if cfg.lam_int_override >= 0:
        lam_int = cfg.lam_int_override
    dI = np.log((1 - cfg.eps_I) * (K - 1) / cfg.eps_I)
    la1, la0 = np.log(ptp_m), np.log(1 - ptp_m)
    lc1, lc0 = np.log(pfp_m), np.log(1 - pfp_m)
    H_tp, H_fp = hb(ptp_m), hb(pfp_m)

    def info_gain(b):                # expected information gain of n_v looks at each site (agents' sensor model)
        pd1 = b * ptp_m + (1 - b) * pfp_m
        ig1 = hb(pd1) - (b * H_tp + (1 - b) * H_fp)
        return np.minimum(cfg.n_v * ig1, hb(b))

    # ---------- metrics ----------
    done = np.zeros(B, bool)
    t_succ = np.full(B, -1)
    roe_viol = np.zeros(B)
    threat_steps = np.zeros(B)
    msgs_down = np.zeros(B)
    msgs_up = np.zeros(B)
    uoe_sum = np.zeros(B)
    icr_sum = np.zeros(B)
    oa_sum = np.zeros(B)
    rho_sum = np.zeros(B)
    nsteps = np.zeros(B)
    qgap_sum = np.zeros(B)
    realign_timer = np.full((B, U), -1)
    realign_vals = []
    outage_run = np.zeros((B, U), int)
    t_reloc = np.full(B, -1)
    reloc_out = np.zeros(B, bool)    # the objective relocated while at least one unit was cut off (same for every controller)
    tr = {k: [] for k in ('pos', 'theta', 'iota', 'k_unit', 'b_unit', 'q_int', 'q_dec', 'link', 'alive',
                          'threat_active', 'b_cmd', 'gamma_u', 'Dbar', 'active')} if trace else None

    def gather_D(rk, tk, k, cells):
        return W.D[rk, tk, k, cells]

    if physics is not None:          # closed-loop co-simulation (B = 1): take-off over the start cells
        assert B == 1
        physics.reset(W, pos[0].copy())

    for t in range(T):
        if physics is not None and done.all():
            break
        active = ~done
        reloc = np.zeros(B, bool)
        # ===== 1. environment =====
        if t > 0:
            u_rel = rng.random(B)
            if cfg.kernel == 'bursty':
                burst = np.where(rng.random(B) < cfg.burst_sw, ~burst, burst)
                reloc = u_rel < np.where(burst, cfg.burst_hi, 0.0)
            else:
                reloc = u_rel < cfg.lam
            if cfg.forced_relocation_t == t:
                reloc[:] = True
            newth = (theta + rng.integers(1, K, B)) % K
            if cfg.kernel == 'local':
                newth = (rng.random(B)[:, None] > Kcdf[theta]).sum(1).clip(0, K - 1)
            if cfg.forced_relocation_t == t and cfg.forced_relocation_site >= 0:
                newth = np.full(B, cfg.forced_relocation_site)
            if theta_seq is not None:
                newth = theta_seq[:, t].astype(int)
                reloc = newth != theta
            first = reloc & (t_reloc < 0) & active
            t_reloc[first] = t
            theta = np.where(reloc, newth, theta)
        threat_active |= (t >= threat_time)
        prev_link = link.copy()
        if t == 0:
            link[:] = True
        else:
            r = rng.random((B, U))
            if cfg.link_common:          # one shared Gilbert-Elliott state (e.g. jammed relay)
                r = np.repeat(r[:, :1], U, 1)
            link = np.where(link, r >= p_fail, r < p_rec)
            if cfg.link_trace:
                link = link_tr[:, :, t].copy()
        if cfg.blackout and cfg.blackout[0] <= t < cfg.blackout[1]:
            link[:] = False
        reloc_out |= reloc & (~link).any(1) & (t < cfg.T)
        # realignment bookkeeping
        restored = link & ~prev_link & (outage_run >= 3)
        outage_run = np.where(link, 0, outage_run + 1)

        # ===== 2. sensing =====
        upos = pos  # (B,N)
        in_range = (W.cheb_site[upos] <= cfg.R_s) & alive[..., None]          # (B,N,K)
        is_obj = (theta[:, None, None] == arK[None, None, :])
        d = rng.random((B, N, K)) < np.where(is_obj, cfg.p_tp, cfg.p_fp)
        a_d = np.where(d, la1, la0)
        c_d = np.where(d, lc1, lc0)
        base = (in_range * c_d).sum(-1)                                        # (B,N)
        diff = in_range * (a_d - c_d)                                          # (B,N,K)
        ll_unit = (base[..., None] + diff).reshape(B, U, P, K).sum(2)          # (B,U,K) log P(obs|theta)
        # detection counts (for HRL features)
        pc = (in_range & d).reshape(B, U, P, K).sum(2)
        nc = (in_range & ~d).reshape(B, U, P, K).sum(2)
        pos_cnt = 0.95 * pos_cnt + pc
        neg_cnt = 0.95 * neg_cnt + nc
        # threat sensing (revealed when a platform is inside an active zone)
        tmask = W.threat[threat_loc]                                           # (B,n)
        inside_thr = tmask[bidx[:, None], upos] & alive & threat_active[:, None]
        unit_sensed = inside_thr.reshape(B, U, P).any(2)
        newly = unit_sensed & ~thr_self
        thr_self |= unit_sensed
        thr_known = np.where(thr_self, threat_loc[:, None] + 1, thr_known)
        pending_threat_report |= newly

        # ===== 3. unit belief update + reports =====
        b_unit = predict(b_unit)
        b_pred = b_unit
        b_unit = _lognorm_update(b_unit, ll_unit, floor=1e-6)
        acc_ll += ll_unit - ll_unit.max(-1, keepdims=True)
        # who reports?
        rep = np.zeros((B, U), bool)
        if method in ('icaif', 'fusion'):
            rmode = cfg.report
        elif cfg.et_report:
            rmode = 'cusum'
        else:
            rmode = 'native'
        if rmode == 'periodic':
            rep = np.full((B, U), t % cfg.report_period == 0)
        elif rmode == 'cusum':
            # excess surprise of the commander's (intended) end state over the unit's own predictive model
            if method == 'icaif':
                ihat = q_int.argmax(-1)
            elif method == 'fusion':
                ihat = bc_recv.argmax(-1)
            else:
                ihat = order
            s_int = -np.take_along_axis(ll_unit, ihat[..., None], -1)[..., 0]
            lmx = ll_unit.max(-1, keepdims=True)
            s_own = -(np.log((b_pred * np.exp(ll_unit - lmx)).sum(-1)) + lmx[..., 0])
            cusum = np.maximum(0.0, cusum + s_int - s_own)
            rep = cusum > cfg.h_report
        elif rmode == 'native':
            if method in ('dc', 'hrl', 'dcfb'):
                rep = np.full((B, U), t % cfg.dc_report_period == 0)
            elif method == 'cpomdp':
                rep = np.ones((B, U), bool)
        rep = rep & link & active[:, None]
        if rep.any():
            ll_rep = np.where(rep[..., None], acc_ll, 0.0).sum(1)              # (B,K)
            b_cmd = _lognorm_update(b_cmd, ll_rep, floor=1e-6)
            acc_ll = np.where(rep[..., None], 0.0, acc_ll)
            cusum = np.where(rep, 0.0, cusum)
            msgs_up += rep.sum(1)
        trep = pending_threat_report & link & active[:, None]
        if trep.any():
            cmd_knows_threat |= trep.any(1)
            pending_threat_report &= ~trep
            msgs_up += (trep & ~rep).sum(1)

        # ===== 4. commander =====
        if t > 0:
            b_cmd = predict(b_cmd)
            isr = rng.random(B) < cfg.p_isr
            corr = rng.random(B) < cfg.rho_isr
            r_site = np.where(corr, theta, (theta + rng.integers(1, K, B)) % K)
            lik = np.where(arK[None] == r_site[:, None], cfg.rho_isr, (1 - cfg.rho_isr) / (K - 1))
            b_cmd = np.where(isr[:, None], _normalize(b_cmd * lik, floor=1e-6), b_cmd)
            cmd_knows_threat |= threat_active & (rng.random(B) < cfg.p_isr_threat)
        if method == 'cpomdp':
            # QMDP-style centralised assignment of all units to one site
            Dall = W.D[1, np.where(cmd_knows_threat, threat_loc + 1, 0)[:, None], :, pos]  # (B,N,K)
            Dall = np.where(alive[..., None], Dall, 0).sum(1) / np.maximum(1, alive.sum(1))[:, None]
            Q = b_cmd - cfg.cpomdp_dist * Dall + cfg.cpomdp_hyst * (arK[None] == iota[:, None])
            iota = Q.argmax(-1)
        else:
            best = b_cmd.argmax(-1)
            sw = b_cmd[bidx, best] > b_cmd[bidx, iota] + cfg.h_cmd
            iota = np.where(sw, best, iota)
        rho_sum += active * (iota == theta)

        # commander's intent precision (confidence-calibrated rule)
        if t > 0:
            pout_hat = (1 - cfg.out_ema) * pout_hat + cfg.out_ema * (~link).mean(1)
        if cfg.gamma_mode == 'calibrated':
            tau_hat = cfg.heartbeat / 2.0 + pout_hat * cfg.out_len
            r_l = max(0.0, 1 - K * lam_m / (K - 1))
            rho = 1.0 / K + (b_cmd[bidx, iota] - 1.0 / K) * r_l ** tau_hat
            rho = np.clip(rho, 1e-6, 1 - 1e-6)
            lo = np.maximum(0.0, np.log(rho * (K - 1) / (1 - rho)))
            gamma_cmd = np.minimum(cfg.gamma_max, cfg.premium * lo / dI)
        else:
            gamma_cmd = np.full(B, cfg.gamma)
        # messages commander -> unit
        constraints_tx = (method != 'icaif') or cfg.constraints_in_intent
        need = (last_sent_iota != iota[:, None]) | (t - last_sent_t >= cfg.heartbeat)
        if constraints_tx:
            need |= cmd_knows_threat[:, None] & ~sent_threat
        if method == 'cpomdp' and not cfg.et_report:
            need = np.ones((B, U), bool)
        send = need & link & active[:, None]
        if t == 0:
            send = np.ones((B, U), bool)
        msgs_down += send.sum(1)
        garble = rng.random((B, U)) < cfg.eps_msg
        offs = np.where(garble, rng.integers(1, K, (B, U)), 0)
        m_content = (iota[:, None] + offs) % K
        if method == 'fusion':       # the commander's belief is sent; a corrupted message has a shifted mode
            bc_msg = b_cmd[bidx[:, None, None], (arK[None, None, :] - offs[..., None]) % K]
        gamma_u = np.where(send, gamma_cmd[:, None], gamma_u)
        gamma_sent_sum += active * gamma_cmd
        last_sent_iota = np.where(send, iota[:, None], last_sent_iota)
        last_sent_t = np.where(send, t, last_sent_t)
        if constraints_tx:
            roe_known = np.where(send, 1, roe_known)
            tx_thr = send & cmd_knows_threat[:, None]
            thr_known = np.where(tx_thr, threat_loc[:, None] + 1, thr_known)
            sent_threat |= tx_thr

        # ===== 5. unit decisions =====
        # cost-to-go of each platform to each site under the unit's known constraints
        rk = roe_known[:, unit_of]
        tk = thr_known[:, unit_of]
        Dk = W.D[rk, tk, :, pos]                                               # (B,N,K)
        aliveU = alive.reshape(B, U, P)
        nal = np.maximum(1, aliveU.sum(-1))
        Dbar = (np.where(alive[..., None], Dk, 0.0).reshape(B, U, P, K).sum(2)) / nal[..., None]

        msg_age = np.where(send, 0, msg_age + 1)
        # ----- evidence from neighbours: moves of platforms of other units within R_obs -----
        logPm_u = None
        if cfg.use_tom and t > 0:
            xy = np.stack([W.xs[pos], W.ys[pos]], -1)                         # (B,N,2)
            dd = np.abs(xy[:, :, None, :] - xy[:, None, :, :]).max(-1)         # (B,N,N)
            dd = np.where(alive[:, :, None], dd, 999)
            dmin = dd.reshape(B, U, P, N).min(2)                               # (B,U,N)
            obs = (dmin <= cfg.R_obs) & alive[:, None, :] & (unit_of[None, None, :] != np.arange(U)[None, :, None])
            D10, C10 = W.D[1, 0], W.C[1, 0]
            nbp = W.nbr[prev_pos]                                              # (B,N,9)
            Q = np.moveaxis(D10[:, nbp], 0, -1) + C10[nbp][..., None]          # (B,N,9,K) cost of each move
            Qnow = np.moveaxis(D10[:, pos], 0, -1) + C10[pos][..., None]       # (B,N,K)
            qmin = Q.min(2)
            lse = np.log(np.exp(-cfg.beta_tom * (Q - qmin[:, :, None])).sum(2)) - cfg.beta_tom * qmin
            logPm = -cfg.beta_tom * Qnow - lse                                 # (B,N,K) log P(move | commitment k)
            obsU = obs.reshape(B, U, U, P)                                     # observer u, observed unit v, platform
            cnt = obsU.sum(-1)                                                 # (B,u,v)
            lp = logPm.reshape(B, U, P, K)
            mean_lp = np.einsum('buvp,bvpk->buvk', obsU.astype(float), lp) / np.maximum(1, cnt)[..., None]
            logPm_u = (mean_lp, cnt)
            if cfg.nb_mode == 'filter':
                # hidden-Markov filter of the commitment of every other unit (moves are evidence about the commitment,
                # not about the intent, so consecutive moves of one unit are not counted as independent evidence)
                b_nb = (1 - cfg.psi_nb) * b_nb + cfg.psi_nb / (K - 1) * (1 - b_nb)
                lik = np.exp(mean_lp - mean_lp.max(-1, keepdims=True))
                upd = _normalize(b_nb * lik, floor=1e-9)
                b_nb = np.where((cnt > 0)[..., None], upd, b_nb)

        def nb_factor(rate):
            # log-likelihood of the commitments of the other units under each candidate end state; an observed unit
            # follows the current end state with probability phi, discounted for its assumed staleness
            if not (cfg.use_tom and cfg.nb_mode == 'filter'):
                return np.zeros((B, U, K))
            r = max(0.0, 1 - K * rate / (K - 1))
            s_fr = 1.0 / K + (1 - 1.0 / K) * r ** (cfg.rho_link * msg_age)                  # (B,U)
            phi = s_fr * cfg.c_follow + (1 - s_fr) * (1 - cfg.c_follow) / (K - 1)
            if cfg.nb_common:
                # exact likelihood when every observed unit holds the same stale intent iota_{t-a}: the product of
                # the commitment likelihoods given the held intent j, mixed over j by P(iota_{t-a}=j | iota_t=i)
                ev = cfg.c_follow * b_nb + (1 - cfg.c_follow) / (K - 1) * (1 - b_nb)       # (B,u,v,K): held intent j
                ev = np.where(selfmask, 1.0, ev)
                lA = np.log(ev + EPS).sum(2)                                               # (B,u,K)
                lA = lA - lA.max(-1, keepdims=True)
                A = np.exp(lA)
                om = s_fr[..., None]
                L = om * A + (1 - om) / (K - 1) * (A.sum(-1, keepdims=True) - A)
                return np.log(L + EPS)
            ph = phi[:, :, None, None]
            Ev = ph * b_nb + (1 - ph) / (K - 1) * (1 - b_nb)                                # (B,u,v,K)
            Ev = np.where(selfmask, 1.0, Ev)
            return np.log(Ev + EPS).sum(2)

        if method == 'icaif':
            # belief over commander's intent
            q_int = (1 - lam_int) * q_int + lam_int / (K - 1) * (1 - q_int)
            lik_m = np.where(arK[None, None] == m_content[..., None], 1 - cfg.eps_msg, cfg.eps_msg / (K - 1))
            q_post = _normalize((1.0 if cfg.intent_reset else q_int) * lik_m, floor=1e-12)
            q_int = np.where(send[..., None], q_post, q_int)
            if cfg.use_tom and cfg.nb_mode == 'step' and logPm_u is not None:
                # per-step accumulation of the moves of other units as evidence about the intent (cut-off units only)
                mean_lp, cnt = logPm_u
                cnt = cnt * (~link)[..., None]
                Pm = np.exp(mean_lp - mean_lp.max(-1, keepdims=True))
                cf = cfg.c_follow
                Pi = cf * Pm + (1 - cf) / (K - 1) * (Pm.sum(-1, keepdims=True) - Pm)
                llt = (np.log(Pi + EPS) * (cnt > 0)[..., None]).sum(2)    # (B,U,K)
                q_int = _lognorm_update(q_int, llt, floor=1e-12)
            q_dec = q_int
            if cfg.use_tom and cfg.nb_mode == 'filter':
                q_nb = _lognorm_update(q_int, nb_factor(lam_int), floor=1e-12)
                q_dec = np.where((~link)[..., None], q_nb, q_int)
            gamma_use = gamma_u
            if cfg.drop_age >= 0:        # timeout rule: a stale intent is dropped altogether
                gamma_use = np.where(msg_age > cfg.drop_age, 0.0, gamma_u)
            G_int = -gamma_use[..., None] * dI * q_dec
            G_loc = -np.log(b_unit)
            IG = info_gain(b_unit) if cfg.epistemic else 0.0
            Gk = G_int + G_loc + cfg.alpha * Dbar - cfg.eta * IG - cfg.zeta * (arK[None, None] == k_unit[..., None])
            k_new = Gk.argmin(-1)
            k_unit = np.where(active[:, None], k_new, k_unit)
        elif method == 'fusion':
            # discounted Bayesian fusion: the received commander belief is propagated with the agents' model
            # (time discount) and pooled with the unit's own belief with weight fuse_w
            bc_recv = np.where(send[..., None], bc_msg, predict_f(bc_recv))
            bc_eff = bc_recv
            if cfg.use_tom and cfg.nb_mode == 'filter':
                bc_eff = np.where((~link)[..., None], _lognorm_update(bc_recv, nb_factor(lam_f), floor=1e-9), bc_recv)
            fused = _normalize(b_unit * np.maximum(bc_eff, 1e-9) ** cfg.fuse_w, floor=1e-9)
            IG = info_gain(fused) if cfg.epistemic else 0.0
            Gk = -np.log(fused) + cfg.alpha * Dbar - cfg.eta * IG - cfg.zeta * (arK[None, None] == k_unit[..., None])
            k_unit = np.where(active[:, None], Gk.argmin(-1), k_unit)
        else:
            order = np.where(send, m_content, order)
            order_age = np.where(send, 0, order_age + 1)
            if method == 'dc' or (method == 'cpomdp' and not cfg.cp_fb):
                k_unit = order.copy()
            elif method == 'dcfb' or (method == 'cpomdp' and cfg.cp_fb):
                # follow the last order; after fb_steps of outage act on the local belief (gamma = 0 agent)
                b_fb = b_unit
                if cfg.use_tom and cfg.nb_mode == 'filter':
                    b_fb = _lognorm_update(b_unit, nb_factor(lam_m), floor=1e-9)
                IG = info_gain(b_fb) if cfg.epistemic else 0.0
                Gl = -np.log(b_fb) + cfg.alpha * Dbar - cfg.eta * IG
                fb = (~link) & (outage_run > cfg.fb_steps)
                k_unit = np.where(active[:, None], np.where(fb, Gl.argmin(-1), order), k_unit)
            elif method == 'hrl':
                f = np.zeros((B, U, K, nf))
                iso = (arK[None, None] == order[..., None])
                f[..., 0] = iso
                f[..., 1] = iso * np.minimum(order_age[..., None] / 20.0, 1.0)
                f[..., 2] = np.tanh(pos_cnt / 3.0)
                f[..., 3] = np.tanh(neg_cnt / 3.0)
                f[..., 4] = np.minimum(Dbar / 30.0, 2.0)
                f[..., 5] = (arK[None, None] == k_unit[..., None])
                f[..., 6] = iso * np.tanh(neg_cnt / 3.0)
                f[..., 7] = iso * (~link)[..., None]
                if nf > 8:
                    orun = np.minimum(outage_run / 10.0, 1.0)[..., None]
                    loc = (arK[None, None] == b_unit.argmax(-1)[..., None])
                    f[..., 8] = loc
                    f[..., 9] = loc * orun
                    f[..., 10] = iso * orun
                if nf > 11:
                    # interactions of outage duration with the margin of the local evidence over the order, and
                    # the end state favoured by the evidence from neighbours
                    marg = np.tanh(5.0 * (b_unit.max(-1) - np.take_along_axis(b_unit, order[..., None], -1)[..., 0]))[..., None]
                    f[..., 11] = loc * orun * marg
                    f[..., 12] = iso * orun * marg
                    NEh = nb_factor(lam_m)
                    nbl = (arK[None, None] == NEh.argmax(-1)[..., None]) & (np.ptp(NEh, -1) > 1e-6)[..., None]
                    f[..., 13] = nbl * orun
                logits = f @ w
                if hrl_train:
                    pr = np.exp(logits - logits.max(-1, keepdims=True))
                    pr /= pr.sum(-1, keepdims=True)
                    cdf = pr.cumsum(-1)
                    k_new = (rng.random((B, U, 1)) > cdf).sum(-1)
                    k_new = np.minimum(k_new, K - 1)
                    fsel = np.take_along_axis(f, k_new[..., None, None].repeat(nf, -1), 2)[:, :, 0]
                    fexp = (pr[..., None] * f).sum(2)
                    hrl_grad += (active[:, None, None] * aliveU.any(-1)[..., None] * (fsel - fexp)).sum(1)
                else:
                    k_new = logits.argmax(-1)
                k_unit = np.where(active[:, None], k_new, k_unit)

        # realignment metric
        realign_timer = np.where(restored & active[:, None], 0, realign_timer)
        aligned = (k_unit == iota[:, None])
        hit = (realign_timer >= 0) & aligned
        if hit.any():
            realign_vals.extend(realign_timer[hit].tolist())
        realign_timer = np.where(hit, -1, realign_timer)
        realign_timer = np.where(realign_timer >= 0, realign_timer + 1, realign_timer)

        # unity of effort / intent consistency
        hasu = aliveU.any(-1)
        cnts = np.stack([((k_unit == k) & hasu).sum(1) for k in range(K)], 1)
        nu = np.maximum(1, hasu.sum(1))
        uoe_sum += active * cnts.max(1) / nu
        icr_sum += active * ((k_unit == iota[:, None]) & hasu).sum(1) / nu
        oa_sum += active * ((k_unit == theta[:, None]) & hasu).sum(1) / nu
        nsteps += active
        qs = np.sort(q_int, -1)
        qgap_sum += active * ((qs[..., -1] - qs[..., -2]) * hasu).sum(1) / nu

        if trace:
            tr['pos'].append(pos.copy()); tr['theta'].append(theta.copy()); tr['iota'].append(iota.copy())
            tr['k_unit'].append(k_unit.copy()); tr['b_unit'].append(b_unit.copy()); tr['q_int'].append(q_int.copy()); tr['q_dec'].append(q_dec.copy())
            tr['link'].append(link.copy()); tr['alive'].append(alive.copy()); tr['threat_active'].append(threat_active.copy())
            tr['b_cmd'].append(b_cmd.copy()); tr['gamma_u'].append(gamma_u.copy()); tr['Dbar'].append(Dbar.copy())
            tr['active'].append(active.copy())

        # ===== 6. platform motion (EFE with goal-shaped + constraint preferences) =====
        kk = k_unit[:, unit_of]                                                # (B,N)
        nb = W.nbr[pos]                                                        # (B,N,9)
        Dm = W.D[rk[..., None], tk[..., None], kk[..., None], nb] + W.C[rk[..., None], tk[..., None], nb]  # (B,N,9)
        Dm = Dm + 1e-3 * rng.random(Dm.shape)
        a = Dm.argmin(-1)
        newpos = np.take_along_axis(nb, a[..., None], -1)[..., 0]
        mv = alive & active[:, None]
        prev_pos = pos.copy()
        pos = np.where(mv, newpos, pos)
        if physics is not None:      # fly the commanded moves; the realised cells close the loop
            pos[0] = physics.advance(t, prev_pos[0], pos[0], alive[0])
        # attrition + violations
        in_thr = tmask[bidx[:, None], pos] & alive & threat_active[:, None] & active[:, None]
        killed = in_thr & (rng.random((B, N)) < cfg.p_kill)
        threat_steps += in_thr.sum(1)
        alive &= ~killed
        roe_viol += (W.roe[pos] & alive & active[:, None]).sum(1)
        # success: >= m alive platforms within Chebyshev 1 of the true objective
        near = (W.cheb_site[pos, theta[:, None]] <= 1) & alive
        succ = (near.sum(1) >= cfg.m_success) & active
        t_succ = np.where(succ, t + 1, t_succ)
        done |= succ

    # censored realignments
    realign_vals.extend(realign_timer[realign_timer >= 0].tolist())
    losses = N - alive.sum(1)
    # failure decomposition: 1 attrition (fewer than m platforms left); 2 plurality of units at a wrong site that
    # is the commander's intended end state; 3 plurality at a wrong site against the intent; 4 plurality at the
    # objective but too few platforms there in time (late or dispersed)
    hasu = alive.reshape(B, U, P).any(-1)
    plural = np.stack([((k_unit == k) & hasu).sum(1) for k in range(K)], 1).argmax(1)
    fail = t_succ <= 0
    cause = np.zeros(B, int)
    enough = alive.sum(1) >= cfg.m_success
    cause[fail & ~enough] = 1
    cause[fail & enough & (plural != theta) & (plural == iota)] = 2
    cause[fail & enough & (plural != theta) & (plural != iota)] = 3
    cause[fail & enough & (plural == theta)] = 4
    out = dict(success=(t_succ > 0).astype(float), t_succ=t_succ, roe_viol=roe_viol, cause=cause,
               threat_steps=threat_steps, losses=losses.astype(float),
               msgs=msgs_down + msgs_up, msgs_down=msgs_down, msgs_up=msgs_up,
               uoe=uoe_sum / np.maximum(1, nsteps), icr=icr_sum / np.maximum(1, nsteps),
               oa=oa_sum / np.maximum(1, nsteps), rho=rho_sum / np.maximum(1, nsteps),
               qgap=qgap_sum / np.maximum(1, nsteps),
               gamma_mean=gamma_sent_sum / np.maximum(1, nsteps),
               t_reloc=t_reloc, reloc_out=reloc_out.astype(float), realign=np.array(realign_vals, float))
    if hrl_train:
        out['hrl_grad'] = hrl_grad
    if trace:
        out['trace'] = {k: np.array(v) for k, v in tr.items()}
        out['threat_loc'] = threat_loc
        out['threat_time'] = threat_time
    return out
