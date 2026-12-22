"""Per-agent implementation of the decision layer for one episode.

Used by the distributed co-simulation (cosim/nodes.py), where the commander, every unit and the world (ground truth,
sensing, Gilbert-Elliott link emulator, PyBullet physics) run as separate processes that exchange JSON datagrams
over UDP.  The equations are those of icaif.sim.run_batch; each class holds only the information
that its agent has.  Messages are plain dicts (JSON on the wire).

run_inprocess() runs the same agents in one process without physics; it is used to check the agent code against
the vectorised simulator and as the decision-layer reference of the co-simulation.
"""
import numpy as np
from .sim import hb, _normalize, _lognorm_update, EPS


def _lam_model(cfg):
    return cfg.lam if cfg.lam_model < 0 else cfg.lam_model


class Truth:
    """Ground truth: objective, threats, links, sensing, attrition, ROE and success (the world node)."""

    def __init__(self, cfg, W, seed):
        self.cfg, self.W = cfg, W
        self.rng = rng = np.random.default_rng(seed)
        K, U, P, G = cfg.K, cfg.U, cfg.P, cfg.G
        self.N = U * P
        self.unit_of = np.repeat(np.arange(U), P)
        pos = np.zeros(self.N, int)
        for u, (x, y) in enumerate(cfg.unit_starts):
            for p in range(P):
                pos[u * P + p] = y * G + (x - 1 + p)
        self.pos, self.prev_pos = pos, pos.copy()
        self.alive = np.ones(self.N, bool)
        self.theta = int(rng.integers(0, K)) if cfg.fixed_theta0 < 0 else cfg.fixed_theta0
        if cfg.kernel == 'local':
            Kl = np.exp(-W.site_dist / cfg.kernel_len)
            np.fill_diagonal(Kl, 0.0)
            self.Kcdf = (Kl / Kl.sum(1, keepdims=True)).cumsum(1)
        self.burst = bool(rng.random() < 0.5) if cfg.kernel == 'bursty' else False
        if cfg.fixed_prior_mode >= 0:
            self.prior_mode = cfg.fixed_prior_mode
        else:
            self.prior_mode = self.theta if rng.random() < cfg.prior_acc else (self.theta + int(rng.integers(1, K))) % K
        self.threat_loc = int(rng.integers(0, W.J))
        self.threat_time = cfg.forced_threat_t if cfg.forced_threat_t >= 0 else int(rng.integers(cfg.threat_t[0], cfg.threat_t[1] + 1))
        self.threat_active = False
        self.p_rec = 1.0 / cfg.out_len
        self.p_fail = self.p_rec * cfg.p_out / max(1e-9, 1 - cfg.p_out)
        self.link = np.ones(U, bool)
        self.thr_self = np.zeros(U, bool)
        self.done, self.t_succ = False, -1
        self.roe_viol = self.threat_steps = 0.0
        self.msgs_up = self.msgs_down = 0

    def env_step(self, t):
        cfg, rng, K, U = self.cfg, self.rng, self.cfg.K, self.cfg.U
        if t > 0:
            u_rel = rng.random()
            if cfg.kernel == 'bursty':
                if rng.random() < cfg.burst_sw:
                    self.burst = not self.burst
                reloc = u_rel < (cfg.burst_hi if self.burst else 0.0)
            else:
                reloc = u_rel < cfg.lam
            if cfg.forced_relocation_t == t:
                reloc = True
            newth = (self.theta + int(rng.integers(1, K))) % K
            if cfg.kernel == 'local':
                newth = int(min(K - 1, (rng.random() > self.Kcdf[self.theta]).sum()))
            if cfg.forced_relocation_t == t and cfg.forced_relocation_site >= 0:
                newth = cfg.forced_relocation_site
            if reloc:
                self.theta = newth
        self.threat_active |= t >= self.threat_time
        if t == 0:
            self.link[:] = True
        else:
            r = rng.random(U)
            if cfg.link_common:
                r[:] = r[0]
            self.link = np.where(self.link, r >= self.p_fail, r < self.p_rec)
        if cfg.blackout and cfg.blackout[0] <= t < cfg.blackout[1]:
            self.link[:] = False

    def observations(self):
        """Per-unit observation messages (raw detections; each unit applies its own sensor model)."""
        cfg, W, rng = self.cfg, self.W, self.rng
        K, U, P = cfg.K, cfg.U, cfg.P
        in_range = (W.cheb_site[self.pos] <= cfg.R_s) & self.alive[:, None]                 # (N,K)
        is_obj = np.arange(K)[None] == self.theta
        d = rng.random((self.N, K)) < np.where(is_obj, cfg.p_tp, cfg.p_fp)
        tmask = W.threat[self.threat_loc]
        inside = tmask[self.pos] & self.alive & self.threat_active
        xs, ys = W.xs[self.pos], W.ys[self.pos]
        dd = np.maximum(abs(xs[:, None] - xs[None]), abs(ys[:, None] - ys[None]))
        dd = np.where(self.alive[:, None], dd, 999)
        out = []
        for u in range(U):
            own = slice(u * P, (u + 1) * P)
            sensed = bool(inside[own].any())
            self.thr_self[u] |= sensed
            dmin = dd[own].min(0)
            seen = (dmin <= cfg.R_obs) & self.alive & (self.unit_of != u)
            out.append(dict(link=bool(self.link[u]), cells=self.pos[own].tolist(), alive=self.alive[own].tolist(),
                            in_range=in_range[own].astype(int).tolist(), det=d[own].astype(int).tolist(),
                            threat=(self.threat_loc + 1) if sensed else 0,
                            seen=[[int(self.unit_of[j]), int(self.prev_pos[j]), int(self.pos[j])]
                                  for j in np.nonzero(seen)[0]]))
        return out

    def isr(self, t):
        cfg, rng, K = self.cfg, self.rng, self.cfg.K
        if t == 0:
            return dict(site=-1, threat=0)
        isr = rng.random() < cfg.p_isr
        corr = rng.random() < cfg.rho_isr
        r_site = self.theta if corr else (self.theta + int(rng.integers(1, K))) % K
        thr = self.threat_active and (rng.random() < cfg.p_isr_threat)
        return dict(site=int(r_site) if isr else -1, threat=(self.threat_loc + 1) if thr else 0)

    def channel(self, msg):
        """Downlink corruption: the content names a wrong end state with probability eps_msg."""
        cfg, K = self.cfg, self.cfg.K
        if msg is None:
            return None
        msg = dict(msg)
        if self.rng.random() < cfg.eps_msg:
            off = int(self.rng.integers(1, K))
            msg['iota'] = (msg['iota'] + off) % K
            if 'bc' in msg:
                bc = np.asarray(msg['bc'])
                msg['bc'] = bc[(np.arange(K) - off) % K].tolist()
        return msg

    def move(self, t, cmd_cells, physics=None):
        cfg, W, rng = self.cfg, self.W, self.rng
        new = np.asarray(cmd_cells, int)
        self.prev_pos = self.pos.copy()
        pos = np.where(self.alive, new, self.pos)
        if physics is not None:
            pos = physics.advance(t, self.prev_pos, pos, self.alive)
        self.pos = np.asarray(pos, int)
        tmask = W.threat[self.threat_loc]
        in_thr = tmask[self.pos] & self.alive & self.threat_active
        killed = in_thr & (rng.random(self.N) < cfg.p_kill)
        self.threat_steps += in_thr.sum()
        self.alive &= ~killed
        self.roe_viol += (W.roe[self.pos] & self.alive).sum()
        near = (W.cheb_site[self.pos, self.theta] <= 1) & self.alive
        if near.sum() >= cfg.m_success:
            self.done, self.t_succ = True, t + 1


class Commander:
    def __init__(self, cfg, W, method, prior_mode):
        self.cfg, self.W, self.method = cfg, W, method
        K, U = cfg.K, cfg.U
        self.lam_m = _lam_model(cfg)
        self.b = np.full(K, (1 - cfg.prior_peak) / (K - 1))
        self.b[prior_mode] = cfg.prior_peak
        self.iota = int(prior_mode)
        self.knows_threat = 0
        self.last_iota = np.full(U, -1)
        self.last_t = np.full(U, -100)
        self.sent_threat = np.zeros(U, bool)
        self.pout_hat = 0.0
        self.dI = np.log((1 - cfg.eps_I) * (K - 1) / cfg.eps_I)

    def predict(self, b):
        K, lm = self.cfg.K, self.lam_m
        return (1 - lm) * b + lm / (K - 1) * (1 - b)

    def step(self, t, reports, isr, link, fleet_cells, fleet_alive):
        """reports: list over units of None or dict(ll=[K], threat=j); returns list over units of None or a message."""
        cfg, K, U, W = self.cfg, self.cfg.K, self.cfg.U, self.W
        ll = np.zeros(K)
        for r in reports:
            if r is None:
                continue
            if r.get('ll') is not None:
                ll += np.asarray(r['ll'])
            if r.get('threat', 0):
                self.knows_threat = r['threat']
        if any(r is not None and r.get('ll') is not None for r in reports):
            self.b = _lognorm_update(self.b, ll, floor=1e-6)
        if t > 0:
            self.b = self.predict(self.b)
            if isr['site'] >= 0:
                lik = np.where(np.arange(K) == isr['site'], cfg.rho_isr, (1 - cfg.rho_isr) / (K - 1))
                self.b = _normalize(self.b * lik, floor=1e-6)
            if isr['threat']:
                self.knows_threat = isr['threat']
        if self.method == 'cpomdp':
            tk = self.knows_threat
            Dall = W.D[1, tk][:, fleet_cells]                                    # (K,N)
            al = np.asarray(fleet_alive, bool)
            Dbar = (Dall * al).sum(1) / max(1, al.sum())
            Q = self.b - cfg.cpomdp_dist * Dbar + cfg.cpomdp_hyst * (np.arange(K) == self.iota)
            self.iota = int(Q.argmax())
        else:
            best = int(self.b.argmax())
            if self.b[best] > self.b[self.iota] + cfg.h_cmd:
                self.iota = best
        if t > 0:
            self.pout_hat = (1 - cfg.out_ema) * self.pout_hat + cfg.out_ema * float((~np.asarray(link)).mean())
        if cfg.gamma_mode == 'calibrated':
            tau_hat = cfg.heartbeat / 2.0 + self.pout_hat * cfg.out_len
            r_l = max(0.0, 1 - K * self.lam_m / (K - 1))
            rho = 1.0 / K + (self.b[self.iota] - 1.0 / K) * r_l ** tau_hat
            rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
            gamma = min(cfg.gamma_max, cfg.premium * max(0.0, np.log(rho * (K - 1) / (1 - rho))) / self.dI)
        else:
            gamma = cfg.gamma
        out = []
        for u in range(U):
            need = (self.last_iota[u] != self.iota) or (t - self.last_t[u] >= cfg.heartbeat)
            if self.method != 'icaif' or cfg.constraints_in_intent:
                need |= bool(self.knows_threat) and not self.sent_threat[u]
            if self.method == 'cpomdp' and not cfg.et_report:
                need = True
            send = (need and link[u]) or t == 0
            if not send:
                out.append(None)
                continue
            self.last_iota[u], self.last_t[u] = self.iota, t
            msg = dict(iota=self.iota, gamma=float(gamma), roe=1, threat=int(self.knows_threat))
            if self.knows_threat and (self.method != 'icaif' or cfg.constraints_in_intent):
                self.sent_threat[u] = True
            if self.method == 'fusion':
                msg['bc'] = self.b.tolist()
            out.append(msg)
        return out


class Unit:
    def __init__(self, cfg, W, method, u, prior_mode, seed):
        self.cfg, self.W, self.method, self.u = cfg, W, method, u
        K = cfg.K
        self.rng = np.random.default_rng(seed)
        self.lam_m = _lam_model(cfg)
        ptp = cfg.p_tp if cfg.p_tp_model < 0 else cfg.p_tp_model
        pfp = cfg.p_fp if cfg.p_fp_model < 0 else cfg.p_fp_model
        self.ptp, self.pfp = ptp, pfp
        self.la1, self.la0, self.lc1, self.lc0 = np.log(ptp), np.log(1 - ptp), np.log(pfp), np.log(1 - pfp)
        self.H_tp, self.H_fp = hb(ptp), hb(pfp)
        self.b = np.full(K, 1.0 / K)
        self.q = np.full(K, 1.0 / K)
        self.k = int(prior_mode)
        self.order = int(prior_mode)
        self.order_age = 0
        self.roe_known, self.thr_known = 0, 0
        self.thr_self = False
        self.pending_threat = False
        self.acc_ll = np.zeros(K)
        self.cusum = 0.0
        self.gamma = cfg.gamma
        self.bc = np.full(K, 1.0 / K)
        self.msg_age = 0
        self.outage_run = 0
        self.lam_int = 0.0 if cfg.static_intent else self.lam_m + cfg.lam_int_extra
        if cfg.lam_int_override >= 0:
            self.lam_int = cfg.lam_int_override
        self.lam_f = self.lam_m + cfg.fuse_lam_extra
        self.b_nb = np.full((cfg.U, K), 1.0 / K)        # commitment filter over the other units
        self.q_dec = self.q.copy()
        self.dI = np.log((1 - cfg.eps_I) * (K - 1) / cfg.eps_I)
        self.link = True
        self.cells = None
        self.alive = None
        self.seen = []

    def predict(self, b, lam):
        K = self.cfg.K
        return (1 - lam) * b + lam / (K - 1) * (1 - b)

    def info_gain(self, b):
        pd1 = b * self.ptp + (1 - b) * self.pfp
        ig1 = hb(pd1) - (b * self.H_tp + (1 - b) * self.H_fp)
        return np.minimum(self.cfg.n_v * ig1, hb(b))

    def on_obs(self, t, obs):
        """Belief update and uplink decision; returns None or a report message."""
        cfg, K = self.cfg, self.cfg.K
        self.link = obs['link']
        self.outage_run = 0 if self.link else self.outage_run + 1
        self.cells = np.asarray(obs['cells'], int)
        self.alive = np.asarray(obs['alive'], bool)
        self.seen = obs['seen']
        inr = np.asarray(obs['in_range'], bool)
        d = np.asarray(obs['det'], bool)
        a_d = np.where(d, self.la1, self.la0)
        c_d = np.where(d, self.lc1, self.lc0)
        ll = ((inr * c_d).sum(-1)[:, None] + inr * (a_d - c_d)).sum(0)                    # (K,)
        if obs['threat'] and not self.thr_self:
            self.pending_threat = True
        if obs['threat']:
            self.thr_self = True
            self.thr_known = obs['threat']
        b_pred = self.predict(self.b, self.lam_m)
        self.b = _lognorm_update(b_pred, ll, floor=1e-6)
        self.acc_ll += ll - ll.max()
        m = self.method
        mode = cfg.report if m in ('icaif', 'fusion') else ('cusum' if cfg.et_report else 'native')
        rep = False
        if mode == 'periodic':
            rep = t % cfg.report_period == 0
        elif mode == 'cusum':
            ihat = int(self.q.argmax()) if m == 'icaif' else (int(self.bc.argmax()) if m == 'fusion' else self.order)
            lmx = ll.max()
            s_own = -(np.log((b_pred * np.exp(ll - lmx)).sum()) + lmx)
            self.cusum = max(0.0, self.cusum + (-ll[ihat]) - s_own)
            rep = self.cusum > cfg.h_report
        elif mode == 'native':
            rep = (t % cfg.dc_report_period == 0) if m in ('dc', 'dcfb') else (m == 'cpomdp')
        msg = None
        if self.link:
            if rep:
                msg = dict(ll=self.acc_ll.tolist())
                self.acc_ll = np.zeros(K)
                self.cusum = 0.0
            if self.pending_threat:
                msg = dict(msg or {}, threat=int(self.thr_known))
                self.pending_threat = False
        return msg

    def _tom(self):
        cfg, W, K = self.cfg, self.W, self.cfg.K
        if not self.seen:
            return np.zeros(K)
        D10, C10 = W.D[1, 0], W.C[1, 0]
        per_unit = {}
        for v, pc, c in self.seen:
            nbp = W.nbr[pc]                                                          # (9,)
            Q = D10[:, nbp].T + C10[nbp][:, None]                                    # (9,K)
            qmin = Q.min(0)
            lse = np.log(np.exp(-cfg.beta_tom * (Q - qmin)).sum(0)) - cfg.beta_tom * qmin
            logPm = -cfg.beta_tom * (D10[:, c] + C10[c]) - lse                       # (K,)
            per_unit.setdefault(v, []).append(logPm)
        llt = np.zeros(K)
        for v, lps in per_unit.items():
            mlp = np.mean(lps, 0)
            Pm = np.exp(mlp - mlp.max())
            Pi = cfg.c_follow * Pm + (1 - cfg.c_follow) / (K - 1) * (Pm.sum() - Pm)
            llt += np.log(Pi + EPS)
        return llt

    def _nb_filter(self, t):
        """Hidden-Markov filter of the commitments of the other units from their observed moves."""
        cfg, W, K = self.cfg, self.W, self.cfg.K
        if not (cfg.use_tom and cfg.nb_mode == 'filter') or t == 0:
            return
        psi = cfg.psi_nb
        self.b_nb = (1 - psi) * self.b_nb + psi / (K - 1) * (1 - self.b_nb)
        D10, C10 = W.D[1, 0], W.C[1, 0]
        per_unit = {}
        for v, pc, c in self.seen:
            nbp = W.nbr[pc]
            Q = D10[:, nbp].T + C10[nbp][:, None]
            qmin = Q.min(0)
            lse = np.log(np.exp(-cfg.beta_tom * (Q - qmin)).sum(0)) - cfg.beta_tom * qmin
            per_unit.setdefault(v, []).append(-cfg.beta_tom * (D10[:, c] + C10[c]) - lse)
        for v, lps in per_unit.items():
            mlp = np.mean(lps, 0)
            self.b_nb[v] = _normalize(self.b_nb[v] * np.exp(mlp - mlp.max()), floor=1e-9)

    def _nb_factor(self, rate):
        cfg, K = self.cfg, self.cfg.K
        if not (cfg.use_tom and cfg.nb_mode == 'filter'):
            return np.zeros(K)
        r = max(0.0, 1 - K * rate / (K - 1))
        s_fr = 1.0 / K + (1 - 1.0 / K) * r ** (cfg.rho_link * self.msg_age)
        phi = s_fr * cfg.c_follow + (1 - s_fr) * (1 - cfg.c_follow) / (K - 1)
        Ev = phi * self.b_nb + (1 - phi) / (K - 1) * (1 - self.b_nb)
        Ev[self.u] = 1.0
        return np.log(Ev + EPS).sum(0)

    def on_intent(self, t, msg):
        """Downlink processing, commitment and platform moves; returns the commanded cells of the platforms."""
        cfg, W, K, P = self.cfg, self.W, self.cfg.K, self.cfg.P
        send = msg is not None
        self.msg_age = 0 if send else self.msg_age + 1
        if send:
            self.gamma = msg['gamma']
            if self.method != 'icaif' or cfg.constraints_in_intent:
                self.roe_known = 1
                if msg.get('threat', 0):
                    self.thr_known = msg['threat']
        rk, tk = self.roe_known, self.thr_known
        Dk = W.D[rk, tk][:, self.cells].T                                            # (P,K)
        nal = max(1, self.alive.sum())
        Dbar = (Dk * self.alive[:, None]).sum(0) / nal
        m = self.method
        arK = np.arange(K)
        self._nb_filter(t)
        if m == 'icaif':
            self.q = self.predict(self.q, self.lam_int)
            if send:
                lik = np.where(arK == msg['iota'], 1 - cfg.eps_msg, cfg.eps_msg / (K - 1))
                self.q = _normalize((1.0 if cfg.intent_reset else self.q) * lik, floor=1e-12)
            if cfg.use_tom and cfg.nb_mode == 'step' and t > 0 and not self.link:
                self.q = _lognorm_update(self.q, self._tom(), floor=1e-12)
            self.q_dec = self.q
            if cfg.use_tom and cfg.nb_mode == 'filter' and not self.link:
                self.q_dec = _lognorm_update(self.q, self._nb_factor(self.lam_int), floor=1e-12)
            g = 0.0 if (cfg.drop_age >= 0 and self.msg_age > cfg.drop_age) else self.gamma
            IG = self.info_gain(self.b) if cfg.epistemic else 0.0
            Gk = -g * self.dI * self.q_dec - np.log(self.b) + cfg.alpha * Dbar - cfg.eta * IG - cfg.zeta * (arK == self.k)
            self.k = int(Gk.argmin())
        elif m == 'fusion':
            self.bc = np.asarray(msg['bc']) if send else self.predict(self.bc, self.lam_f)
            bce = self.bc
            if cfg.use_tom and cfg.nb_mode == 'filter' and not self.link:
                bce = _lognorm_update(self.bc, self._nb_factor(self.lam_f), floor=1e-9)
            fused = _normalize(self.b * np.maximum(bce, 1e-9) ** cfg.fuse_w, floor=1e-9)
            IG = self.info_gain(fused) if cfg.epistemic else 0.0
            Gk = -np.log(fused) + cfg.alpha * Dbar - cfg.eta * IG - cfg.zeta * (arK == self.k)
            self.k = int(Gk.argmin())
        else:
            if send:
                self.order, self.order_age = msg['iota'], 0
            else:
                self.order_age += 1
            if m == 'dc' or (m == 'cpomdp' and not cfg.cp_fb):
                self.k = self.order
            elif m == 'dcfb' or (m == 'cpomdp' and cfg.cp_fb):
                if (not self.link) and self.outage_run > cfg.fb_steps:
                    bfb = self.b
                    if cfg.use_tom and cfg.nb_mode == 'filter':
                        bfb = _lognorm_update(self.b, self._nb_factor(self.lam_m), floor=1e-9)
                    IG = self.info_gain(bfb) if cfg.epistemic else 0.0
                    self.k = int((-np.log(bfb) + cfg.alpha * Dbar - cfg.eta * IG).argmin())
                else:
                    self.k = self.order
        nb = W.nbr[self.cells]                                                       # (P,9)
        Dm = W.D[rk, tk, self.k][nb] + W.C[rk, tk][nb] + 1e-3 * self.rng.random(nb.shape)
        new = nb[np.arange(P), Dm.argmin(-1)]
        return np.where(self.alive, new, self.cells).tolist()


def run_inprocess(cfg, W, method, seed, physics=None, log=None):
    """One episode with all agents in one process (no ROS); returns the episode metrics."""
    tr = Truth(cfg, W, seed)
    cmd = Commander(cfg, W, method, tr.prior_mode)
    units = [Unit(cfg, W, method, u, tr.prior_mode, seed * 31 + u + 1) for u in range(cfg.U)]
    if physics is not None:
        physics.reset(W, tr.pos.copy())
    for t in range(cfg.T):
        tr.env_step(t)
        obs = tr.observations()
        reps = [units[u].on_obs(t, obs[u]) for u in range(cfg.U)]
        tr.msgs_up += sum(r is not None for r in reps)
        msgs = cmd.step(t, reps, tr.isr(t), tr.link.copy(), tr.pos.copy(), tr.alive.copy())
        tr.msgs_down += sum(m is not None for m in msgs)
        msgs = [tr.channel(m) for m in msgs]
        cells = []
        for u in range(cfg.U):
            cells += units[u].on_intent(t, msgs[u])
        tr.move(t, cells, physics)
        if log is not None:
            log(t, tr, cmd, units)
        if tr.done:
            break
    return dict(success=float(tr.done), t_succ=tr.t_succ, roe=float(tr.roe_viol), msgs=tr.msgs_up + tr.msgs_down,
                losses=float(cfg.U * cfg.P - tr.alive.sum()), threat_steps=float(tr.threat_steps))
