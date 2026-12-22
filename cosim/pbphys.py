"""Physical layer of the distributed co-simulation: twelve rotor-level quadrotors in PyBullet.

Each vehicle is a rigid body (1.5 kg, X configuration, arm 0.17 m) driven by four rotors with first-order motor lag
and quadratic thrust and drag-torque maps (RotorS reference values).  An on-board cascaded controller of the
geometric type (velocity loop -> thrust vector and desired attitude on SO(3) -> body moments) converts velocity
set-points into rotor-speed commands; it runs at the physics rate of 250 Hz.  A mean wind of 3 m/s with
Ornstein-Uhlenbeck gusts acts on every vehicle through linear aerodynamic drag.

The waypoint tracker, separation layer, geofence and quantisation reproduce the Gazebo layer of the original
co-simulation (gazebo/rosgz.py): set-points are issued at 25 Hz, one decision step lasts 2.5 s, and the realised
cells of the vehicles close the loop of the decision layer.
"""
import math
import numpy as np
import pybullet as pb

L = 6.0                                   # metres per grid cell
ALT = (8.0, 18.0, 28.0, 38.0)             # altitude layer of each unit (m)
SLOT = ((-2.0, 0.0), (0.0, 2.0), (2.0, 0.0))
DZ = (0.0, 3.0, 6.0)                      # altitude stagger inside a unit (m)
G0 = 9.81
# vehicle (RotorS/X3-type quadrotor)
MASS = 1.5
J = np.array([0.0291, 0.0291, 0.0552])    # principal moments of inertia (kg m^2), box 0.47 x 0.47 x 0.11 m
ARM = 0.17
KF = 8.54858e-6                           # thrust coefficient (N s^2)
KM = 0.016                                # drag-torque to thrust ratio (m)
WMAX = 838.0                              # maximum rotor speed (rad/s)
TAU_UP, TAU_DN = 0.0125, 0.025            # motor time constants (s)
CD = 0.35                                 # linear aerodynamic drag (N s/m)
# rotor layout (X configuration): positions and spin directions (+1 counter-clockwise)
_RP = ARM / math.sqrt(2.0) * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)
_SPIN = np.array([1, -1, 1, -1], float)
_MIX = np.vstack([np.ones(4), _RP[:, 1], -_RP[:, 0], KM * _SPIN])     # [f, Mx, My, Mz] = _MIX @ rotor thrusts
_MIXI = np.linalg.inv(_MIX)


def _allocate(f, M, fmax):
    """Rotor thrusts for collective thrust f and body moments M with desaturation: the collective thrust is kept,
    the yaw moment is scaled first and then the roll and pitch moments, so that every rotor stays in [0, fmax]."""
    base = np.einsum('ij,nj->ni', _MIXI[:, :1], f[:, None])                    # (n,4) equal share of f

    def scale(Mpart, base):
        d = np.einsum('ij,nj->ni', _MIXI[:, 1:], Mpart)                       # (n,4) moment part
        with np.errstate(divide='ignore', invalid='ignore'):
            hi = np.where(d > 1e-12, (fmax - base) / d, np.inf)
            lo = np.where(d < -1e-12, (0.0 - base) / d, np.inf)
        s = np.minimum(1.0, np.minimum(hi, lo).min(1)).clip(0.0, 1.0)
        return s
    Mrp = M.copy(); Mrp[:, 2] = 0.0
    s_rp = scale(Mrp, base)
    Mrp *= s_rp[:, None]
    base2 = base + np.einsum('ij,nj->ni', _MIXI[:, 1:], Mrp)
    My = np.zeros_like(M); My[:, 2] = M[:, 2]
    s_y = scale(My, base2)
    fr = base2 + np.einsum('ij,nj->ni', _MIXI[:, 1:], My * s_y[:, None])
    return fr.clip(0.0, fmax)


def _hat(v):
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def _vee(M):
    return np.stack([M[..., 2, 1], M[..., 0, 2], M[..., 1, 0]], -1)


class Fleet:
    """PyBullet world with N quadrotors; step() advances the physics by one 4 ms step."""

    def __init__(self, W, n, units_p=3, wind=3.0, seed=0, dt=0.004):
        self.W, self.n, self.P, self.dt = W, n, units_p, dt
        self.rng = np.random.default_rng(seed + 7919)
        self.cid = pb.connect(pb.DIRECT)
        pb.setTimeStep(dt, physicsClientId=self.cid)
        pb.setGravity(0, 0, -G0, physicsClientId=self.cid)
        pb.setPhysicsEngineParameter(numSolverIterations=10, physicsClientId=self.cid)
        ground = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=self.cid)
        pb.createMultiBody(0, ground, physicsClientId=self.cid)
        G = W.cfg.G
        for c in np.nonzero(W.obst)[0]:              # islets: 3 m high static blocks
            x, y = (c % G) * L, (c // G) * L
            cs = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[L / 2, L / 2, 1.5], physicsClientId=self.cid)
            pb.createMultiBody(0, cs, basePosition=[x, y, 1.5], physicsClientId=self.cid)
        body = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.235, 0.235, 0.055], physicsClientId=self.cid)
        self.ids = []
        for i in range(n):
            b = pb.createMultiBody(MASS, body, basePosition=[0, 0, 0.1 + 0.2 * i], physicsClientId=self.cid)
            pb.changeDynamics(b, -1, localInertiaDiagonal=J.tolist(), linearDamping=0.0, angularDamping=0.0,
                              physicsClientId=self.cid)
            self.ids.append(b)
        for i in range(n):                            # vehicles do not collide with each other (separation layer)
            for j in range(i + 1, n):
                pb.setCollisionFilterPair(self.ids[i], self.ids[j], -1, -1, 0, physicsClientId=self.cid)
        self.w = np.full((n, 4), math.sqrt(MASS * G0 / 4 / KF))
        ang = self.rng.uniform(0, 2 * math.pi)
        self.wind_mean = wind * np.array([math.cos(ang), math.sin(ang), 0.0])
        self.gust = np.zeros(3)
        self.alive = np.ones(n, bool)
        # controller gains (natural frequency 10 rad/s on attitude, 2.7 1/s on velocity)
        self.kv = np.array([2.7, 2.7, 2.7])
        self.v_sp = np.zeros((n, 3))              # smoothed velocity set-point (first-order, 0.1 s)
        wn, zeta = 10.0, 0.9
        self.kR = J * wn * wn
        self.kW = J * 2 * zeta * wn
        self.read()

    def place(self, xyz):
        for i, b in enumerate(self.ids):
            pb.resetBasePositionAndOrientation(b, xyz[i].tolist(), [0, 0, 0, 1], physicsClientId=self.cid)
            pb.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0], physicsClientId=self.cid)
        self.read()

    def read(self):
        n = self.n
        self.pos = np.zeros((n, 3)); self.vel = np.zeros((n, 3)); self.R = np.zeros((n, 3, 3)); self.om = np.zeros((n, 3))
        for i, b in enumerate(self.ids):
            p, q = pb.getBasePositionAndOrientation(b, physicsClientId=self.cid)
            v, w = pb.getBaseVelocity(b, physicsClientId=self.cid)
            self.pos[i] = p; self.vel[i] = v
            self.R[i] = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
            self.om[i] = self.R[i].T @ np.asarray(w)              # body rates
        self.yaw = np.arctan2(self.R[:, 1, 0], self.R[:, 0, 0])

    def step(self, v_cmd):
        """One physics step with velocity set-points v_cmd (n,3) in the world frame."""
        n, dt = self.n, self.dt
        # ---- on-board controller (velocity -> thrust vector -> attitude -> moments) ----
        self.v_sp += (v_cmd - self.v_sp) * (dt / 0.1)
        acc = self.kv * (self.v_sp - self.vel) + np.array([0, 0, G0])
        h = np.linalg.norm(acc[:, :2], axis=1)
        hmax = acc[:, 2].clip(1.0, None) * math.tan(math.radians(35.0))        # tilt limit 35 deg
        acc[:, :2] *= np.minimum(1.0, hmax / np.maximum(h, 1e-9))[:, None]
        F = MASS * acc
        b3 = F / np.linalg.norm(F, axis=1, keepdims=True)
        b1c = np.stack([np.ones(n), np.zeros(n), np.zeros(n)], 1)             # yaw set-point 0
        b2 = np.cross(b3, b1c); b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
        b1 = np.cross(b2, b3)
        Rd = np.stack([b1, b2, b3], -1)
        eR = 0.5 * _vee(np.einsum('nji,njk->nik', Rd, self.R) - np.einsum('nji,njk->nik', self.R, Rd))
        eW = self.om
        M = -self.kR * eR - self.kW * eW + np.cross(self.om, J * self.om)
        fmax = KF * WMAX ** 2
        f = np.einsum('ni,ni->n', F, self.R[:, :, 2]).clip(0.4 * MASS * G0, 0.9 * 4 * fmax)
        fr = _allocate(f, M, fmax)
        w_cmd = np.sqrt(fr / KF)
        tau = np.where(w_cmd > self.w, TAU_UP, TAU_DN)
        self.w += (w_cmd - self.w) * (dt / tau)
        self.w[~self.alive] = 0.0
        # ---- actual rotor forces, drag and wind ----
        fi = KF * self.w ** 2
        wrench = np.einsum('ij,nj->ni', _MIX, fi)                              # [f, Mx, My, Mz] in the body frame
        self.gust += -self.gust * dt / 2.0 + 1.0 * math.sqrt(2 * dt / 2.0) * self.rng.standard_normal(3) * np.array([1, 1, 0.3])
        wind = self.wind_mean + self.gust
        Fw = np.einsum('nij,j->ni', self.R, np.array([0, 0, 1.0])) * wrench[:, :1] - CD * (self.vel - wind)
        Mw = np.einsum('nij,nj->ni', self.R, wrench[:, 1:])
        for i, b in enumerate(self.ids):
            pos = self.pos[i].tolist()
            pb.applyExternalForce(b, -1, Fw[i].tolist(), pos, pb.WORLD_FRAME, physicsClientId=self.cid)
            pb.applyExternalTorque(b, -1, Mw[i].tolist(), pb.WORLD_FRAME, physicsClientId=self.cid)
        pb.stepSimulation(physicsClientId=self.cid)
        self.read()

    def close(self):
        try:
            pb.disconnect(physicsClientId=self.cid)
        except Exception:
            pass


class PbPhysics:
    """Physical layer with the interface of icaif.agents.Truth.move: reset(W, cells) and advance(...)."""

    def __init__(self, units, units_p=3, wind=3.0, seed=0, dt_dec=2.5, tick=0.04, kp=2.0, kpz=2.5,
                 vmax_xy=7.0, vmax_z=3.0, takeoff=16.0, log_every=5, geofence=2):
        self.U, self.P = units, units_p
        self.N = units * units_p
        self.wind, self.seed = wind, seed
        self.dt_dec, self.tick, self.kp, self.kpz = dt_dec, tick, kp, kpz
        self.vxy, self.vz, self.takeoff_s, self.log_every, self.gf = vmax_xy, vmax_z, takeoff, log_every, geofence
        self.simt = 0.0
        self.log = dict(t=[], pos=[], ref=[], phase=[])
        self.track_err, self.k = [], 0
        self.incursion = 0
        self.nogo_ticks = 0
        self.roe_ticks = 0
        self.min_sep = np.inf

    # ------------------------------------------------------------------ helpers (as in gazebo/rosgz.py)
    def _separation(self, v, d0=5.0, k=12.0):
        pos = self.fl.pos
        dp = pos[:, None, :] - pos[None, :, :]
        d = np.linalg.norm(dp, axis=-1) + np.eye(self.N) * 1e9
        w = np.where(d < d0, k * (1.0 / d - 1.0 / d0) / d, 0.0)
        rep = (w[..., None] * dp).sum(1)
        rep[~self.alive] = 0.0
        return v + rep

    def _logical(self):
        sl = np.array([SLOT[i % self.P] for i in range(self.N)])
        return self.fl.pos[:, :2] - sl

    def _geofence_cbf(self, v, d_act=4.5, d_safe=1.2, k_cbf=1.2, vpush=3.0):
        """Barrier-function geofence: with h = d - d_safe the distance margin of the logical position to a no-go
        cell, the velocity component towards the cell is limited to k_cbf * h, and a restoring velocity acts once
        h < 0.  Applied after the separation layer, so that it has priority over it."""
        G = self.W.cfg.G
        lp = self._logical()
        for i in np.nonzero(self.alive)[0]:
            lx, ly = lp[i]
            cx, cy = int(round(lx / L)), int(round(ly / L))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < G and 0 <= ny < G) or not self.nogo[ny * G + nx]:
                        continue
                    x0, x1, y0, y1 = (nx - 0.5) * L, (nx + 0.5) * L, (ny - 0.5) * L, (ny + 0.5) * L
                    qx, qy = min(max(lx, x0), x1), min(max(ly, y0), y1)
                    ddx, ddy = lx - qx, ly - qy
                    dist = math.hypot(ddx, ddy)
                    if dist < 1e-9:
                        e = [(lx - x0, -1.0, 0.0), (x1 - lx, 1.0, 0.0), (ly - y0, 0.0, -1.0), (y1 - ly, 0.0, 1.0)]
                        pen, ux, uy = min(e)
                        dist = -pen
                    elif dist < d_act:
                        ux, uy = ddx / dist, ddy / dist
                    else:
                        continue
                    h = dist - d_safe
                    vin = -(v[i, 0] * ux + v[i, 1] * uy)
                    lim = k_cbf * h
                    if vin > lim:
                        v[i, 0] += (vin - lim) * ux; v[i, 1] += (vin - lim) * uy
                    if h < 0:
                        s = min(1.0, -h / d_safe)
                        v[i, 0] += vpush * s * ux; v[i, 1] += vpush * s * uy
        return v

    def _sat(self, v):
        h = np.linalg.norm(v[:, :2], axis=1, keepdims=True)
        v[:, :2] *= np.minimum(1.0, self.vxy / np.maximum(h, 1e-9))
        v[:, 2] = np.clip(v[:, 2], -self.vz, self.vz)
        return v

    def ref_of(self, cells):
        G = self.W.cfg.G
        r = np.zeros((self.N, 3))
        for i in range(self.N):
            r[i, 0] = (cells[i] % G) * L + SLOT[i % self.P][0]
            r[i, 1] = (cells[i] // G) * L + SLOT[i % self.P][1]
            r[i, 2] = ALT[i // self.P] + DZ[i % self.P]
        return r

    def quantise(self, i):
        G = self.W.cfg.G
        x, y = self.fl.pos[i, 0] - SLOT[i % self.P][0], self.fl.pos[i, 1] - SLOT[i % self.P][1]
        cx, cy = int(np.clip(round(x / L), 0, G - 1)), int(np.clip(round(y / L), 0, G - 1))
        best, bd = None, np.inf
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < G and 0 <= ny < G and not self.W.obst[ny * G + nx]:
                    dd = (nx * L - x) ** 2 + (ny * L - y) ** 2
                    if dd < bd:
                        best, bd = ny * G + nx, dd
        return best

    def _tick(self, v, ref, phase):
        nsub = int(round(self.tick / self.fl.dt))
        for _ in range(nsub):
            self.fl.step(v)
        self.simt += self.tick
        self._record(ref, phase)

    def _record(self, ref, phase):
        self.k += 1
        pos = self.fl.pos
        G = self.W.cfg.G
        live = self.alive & (pos[:, 2] > 1.0)
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1) + np.eye(self.N) * 1e9
        if live.sum() > 1:
            self.min_sep = min(self.min_sep, d[np.ix_(live, live)].min())
        cx = np.round(pos[:, 0] / L).astype(int).clip(0, G - 1)
        cy = np.round(pos[:, 1] / L).astype(int).clip(0, G - 1)
        self.incursion += int((self.W.obst[cy * G + cx] & live).sum())
        lp = self._logical()
        lx = np.clip(np.round(lp[:, 0] / L).astype(int), 0, G - 1); ly = np.clip(np.round(lp[:, 1] / L).astype(int), 0, G - 1)
        self.nogo_ticks += int((self.nogo[ly * G + lx] & live).sum())
        self.roe_ticks += int((self.W.roe[ly * G + lx] & live).sum())
        if self.k % self.log_every == 0:
            self.log['t'].append(self.simt); self.log['pos'].append(pos.copy())
            self.log['ref'].append(ref.copy()); self.log['phase'].append(phase)

    # ------------------------------------------------------------------ interface used by Truth.move
    def reset(self, W, cells):
        self.W = W
        self.nogo = W.obst | W.roe
        self.alive = np.ones(self.N, bool)
        self.fl = Fleet(W, self.N, self.P, wind=self.wind, seed=self.seed)
        ref = self.ref_of(cells)
        start = ref.copy(); start[:, 2] = 0.06
        self.fl.place(start)
        for _ in range(int(round(self.takeoff_s / self.tick))):
            v = self._sat(self._separation(self.kp * (ref - self.fl.pos)))
            self._tick(v, ref, -1)
        self.t_mission0 = self.simt

    def _waypoints(self, prev_cells, cmd_cells):
        G = self.W.cfg.G
        r0, r1 = self.ref_of(prev_cells), self.ref_of(cmd_cells)
        mid = 0.5 * (r0 + r1)
        for i in range(self.N):
            x0, y0 = prev_cells[i] % G, prev_cells[i] // G
            x1, y1 = cmd_cells[i] % G, cmd_cells[i] // G
            dx, dy = x1 - x0, y1 - y0
            if abs(dx) == 1 and abs(dy) == 1:
                a_free = not self.nogo[y0 * G + x1]
                b_free = not self.nogo[y1 * G + x0]
                if not (a_free and b_free):
                    if a_free:
                        mid[i, 0], mid[i, 1] = r1[i, 0], r0[i, 1]
                    elif b_free:
                        mid[i, 0], mid[i, 1] = r0[i, 0], r1[i, 1]
        return r0, mid, r1

    def advance(self, t, prev_cells, cmd_cells, alive):
        self.alive = np.asarray(alive, bool).copy()
        self.fl.alive = self.alive
        prev_cells = np.asarray(prev_cells, int); cmd_cells = np.asarray(cmd_cells, int)
        r0, rm, r1 = self._waypoints(prev_cells, cmd_cells)
        l1 = np.linalg.norm(rm - r0, axis=1); l2 = np.linalg.norm(r1 - rm, axis=1)
        ltot = np.maximum(l1 + l2, 1e-9)
        n = int(round(self.dt_dec / self.tick))
        pos = self.fl.pos
        for k in range(n):
            pos = self.fl.pos
            s = (k + 1) / n
            dist = s * ltot
            seg1 = dist <= l1
            f1 = np.where(l1 > 1e-9, np.minimum(dist / np.maximum(l1, 1e-9), 1.0), 1.0)
            f2 = np.where(l2 > 1e-9, np.clip((dist - l1) / np.maximum(l2, 1e-9), 0.0, 1.0), 1.0)
            ref = np.where(seg1[:, None], r0 + f1[:, None] * (rm - r0), rm + f2[:, None] * (r1 - rm))
            dirv = np.where(seg1[:, None], rm - r0, r1 - rm)
            dl = np.where(seg1, np.maximum(l1, 1e-9), np.maximum(l2, 1e-9))
            vff = np.where((ltot > 1e-6)[:, None], dirv / dl[:, None] * (ltot / self.dt_dec)[:, None], 0.0)
            v = vff + self.kp * (ref - pos)
            v[:, 2] = vff[:, 2] + self.kpz * (ref[:, 2] - pos[:, 2])
            v = self._separation(v)
            if self.gf == 2:
                v = self._geofence_cbf(v)
            v = self._sat(v)
            dead = ~self.alive
            v[dead] = 0.0
            v[dead, 2] = np.where(pos[dead, 2] > 0.4, -2.0, 0.0)
            self._tick(v, ref, t)
        err = np.linalg.norm(self.fl.pos - r1, axis=1)
        self.track_err.append(np.where(self.alive, err, np.nan))
        out = cmd_cells.copy()
        for i in range(self.N):
            out[i] = self.quantise(i) if self.alive[i] else prev_cells[i]
        return out

    def close(self):
        self.fl.close()
