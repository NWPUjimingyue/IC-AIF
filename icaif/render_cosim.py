"""PyBullet rendering of one co-simulation episode (Fig. 6(a)).

The scene is rebuilt from the mission layout and the logged rotor-level positions of the
twelve quadrotors (results/cosim/*.npz) and rendered with the TinyRenderer of PyBullet,
the physics engine of the co-simulation. Vehicles are drawn enlarged 13 times at their final
positions, with a line down to the sea surface. Every unit has its own colour and dash pattern (readable in
greyscale), and white spheres mark the positions of the vehicles when the command links fail.

    python -m icaif.render_cosim results/cosim/blackout_IC-AIF_1004.npz out.png
"""
import json
import sys

import numpy as np
import pybullet as p
from PIL import Image

CELL = 6.0                                   # metres per grid cell, as in the co-simulation
UCOL = [(0.122, 0.306, 0.549), (0.722, 0.396, 0.059), (0.482, 0.227, 0.420), (0.290, 0.290, 0.290)]
UDASH = [None, (10, 4), (3, 3), (10, 3, 3, 3)]     # dash patterns of the units (samples on, off, ...)
SEA = (0.76, 0.80, 0.84, 1)
GRID = (0.55, 0.61, 0.67, 1)
SAND = (0.60, 0.59, 0.56, 1)
ROCK = (0.36, 0.35, 0.33, 1)
ROE = (0.612, 0.165, 0.133, 1)
THREAT = (0.612, 0.165, 0.133, 1)
PLAT = (0.35, 0.35, 0.36, 1)
HULL = (0.18, 0.18, 0.20, 1)
DECK = (0.86, 0.86, 0.84, 1)


def _box(cid, c, he, rgba):
    v = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=rgba, physicsClientId=cid)
    return p.createMultiBody(0, -1, v, basePosition=c, physicsClientId=cid)


def _cyl(cid, c, r, h, rgba):
    v = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, rgbaColor=rgba, physicsClientId=cid)
    return p.createMultiBody(0, -1, v, basePosition=c, physicsClientId=cid)


def _quat_z_to(d):
    """Quaternion that turns the z-axis onto the unit vector d."""
    z = np.array([0.0, 0.0, 1.0]); d = d / np.linalg.norm(d)
    a = np.cross(z, d); s = np.linalg.norm(a); c = float(z @ d)
    if s < 1e-9:
        return [0, 0, 0, 1] if c > 0 else [1, 0, 0, 0]
    ang = np.arctan2(s, c); a = a / s
    return list(np.r_[a * np.sin(ang / 2), np.cos(ang / 2)])


def _tube(cid, pts, r, rgba, nseg=8):
    """Smooth tube mesh of radius r along the polyline pts (n, 3)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return
    T = np.gradient(pts, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([0.0, 0.0, 1.0]); V, N, I = [], [], []
    for j, (c, t) in enumerate(zip(pts, T)):
        u = np.cross(t, ref if abs(t @ ref) < 0.9 else np.array([1.0, 0, 0])); u /= np.linalg.norm(u)
        w = np.cross(t, u)
        for m in range(nseg):
            ang = 2 * np.pi * m / nseg; nrm = np.cos(ang) * u + np.sin(ang) * w
            V.append(list(c + r * nrm)); N.append(list(nrm))
    for j in range(len(pts) - 1):
        for m in range(nseg):
            a0, a1 = j * nseg + m, j * nseg + (m + 1) % nseg
            b0, b1 = a0 + nseg, a1 + nseg
            I += [a0, b0, a1, a1, b0, b1]
    v = p.createVisualShape(p.GEOM_MESH, vertices=V, indices=I, normals=N, rgbaColor=rgba, physicsClientId=cid)
    p.createMultiBody(0, -1, v, basePosition=[0, 0, 0], physicsClientId=cid)


def _quad(cid, pos, yaw, rgba, k):
    """X-configuration quadrotor: body, four arms and four rotor discs, enlarged by k."""
    arm, rr = 0.26 * k, 0.12 * k
    q0 = p.getQuaternionFromEuler([0, 0, yaw])
    vis, lp, lo = [], [], []
    for i in range(4):
        a = yaw + np.pi / 4 + i * np.pi / 2
        va = p.createVisualShape(p.GEOM_BOX, halfExtents=[arm / 2, 0.018 * k, 0.012 * k], rgbaColor=(0.12, 0.12, 0.12, 1),
                                 physicsClientId=cid)
        vis.append(va); lp.append([np.cos(a) * arm / 2, np.sin(a) * arm / 2, 0]); lo.append(p.getQuaternionFromEuler([0, 0, a]))
        vr = p.createVisualShape(p.GEOM_CYLINDER, radius=rr, length=0.012 * k, rgbaColor=rgba, physicsClientId=cid)
        vis.append(vr); lp.append([np.cos(a) * arm, np.sin(a) * arm, 0.03 * k]); lo.append([0, 0, 0, 1])
    vb = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.07 * k, 0.07 * k, 0.03 * k], rgbaColor=rgba, physicsClientId=cid)
    n = len(vis)
    return p.createMultiBody(0, -1, vb, basePosition=pos, baseOrientation=[0, 0, 0, 1],
                             linkMasses=[0] * n, linkCollisionShapeIndices=[-1] * n, linkVisualShapeIndices=vis,
                             linkPositions=lp, linkOrientations=lo, linkInertialFramePositions=[[0, 0, 0]] * n,
                             linkInertialFrameOrientations=[[0, 0, 0, 1]] * n, linkParentIndices=[0] * n,
                             linkJointTypes=[p.JOINT_FIXED] * n, linkJointAxis=[[0, 0, 1]] * n, physicsClientId=cid)


def _dashed(cid, pts, r, rgba, pattern):
    """Tube along pts, drawn in pieces by the on/off pattern (in samples); solid for pattern None."""
    if pattern is None:
        _tube(cid, pts, r, rgba)
        return
    j, q, n = 0, 0, len(pts)
    while j < n - 1:
        on = pattern[q % len(pattern)]
        if q % 2 == 0:
            _tube(cid, pts[j:min(n, j + on + 1)], r, rgba)
        j += on; q += 1


def build(cid, cfg, d, k=13.0, r_trail=0.5, sub=2):
    G = cfg.G * CELL
    _box(cid, [G / 2, G / 2, -0.5], [900, 900, 0.5], SEA)
    for v in np.arange(0, G + 1e-6, 5 * CELL):              # grid every 30 m and the border of the mission area
        w = 0.35 if v in (0, G) else 0.14
        _box(cid, [v - CELL / 2, G / 2 - CELL / 2, 0.02], [w, G / 2, 0.02], GRID)
        _box(cid, [G / 2 - CELL / 2, v - CELL / 2, 0.02], [G / 2, w, 0.02], GRID)
    for (x0, x1, y0, y1) in cfg.obstacles:                  # islands (3 m tall, as in the physics layer)
        cx, cy = (x0 + x1) / 2 * CELL, (y0 + y1) / 2 * CELL
        hx, hy = (x1 - x0 + 1) * CELL / 2, (y1 - y0 + 1) * CELL / 2
        _box(cid, [cx, cy, 0.4], [hx, hy, 0.4], SAND)
        _box(cid, [cx, cy, 1.9], [hx - 1.6, hy - 1.6, 1.1], ROCK)
    for (x0, x1, y0, y1) in cfg.roe:                        # ROE band on the sea surface
        cx, cy = (x0 + x1) / 2 * CELL, (y0 + y1) / 2 * CELL
        _box(cid, [cx, cy, 0.12], [(x1 - x0 + 1) * CELL / 2, (y1 - y0 + 1) * CELL / 2, 0.12], ROE)
    tc = cfg.threat_centers[int(d['threat_loc'])]           # pop-up threat zone with its radar mast
    _cyl(cid, [tc[0] * CELL, tc[1] * CELL, 0.10], cfg.threat_radius * CELL, 0.2, THREAT)
    _cyl(cid, [tc[0] * CELL, tc[1] * CELL, 3.0], 0.5, 6.0, HULL)
    obj = int(d['theta'][-1])
    for j, (sx, sy) in enumerate(cfg.sites):                # candidate sites; vessel at the final objective
        x, y = sx * CELL, sy * CELL
        if j == obj:
            _box(cid, [x, y, 0.9], [5.5, 1.8, 0.9], HULL)
            _box(cid, [x - 1.0, y, 2.6], [2.0, 1.3, 0.8], DECK)
            _cyl(cid, [x - 1.0, y, 4.4], 0.15, 2.0, HULL)
        else:
            _cyl(cid, [x, y, 0.9], 2.0, 1.8, PLAT)
            _cyl(cid, [x, y, 1.9], 1.2, 0.2, DECK)
    P, ph, link = d['log_pos'], d['log_phase'], d['link']
    down = np.array([(s >= 0) and (not link[min(s, len(link) - 1)].any()) for s in ph])
    idx = np.arange(0, P.shape[0], sub)
    i_loss = int(np.argmax(down)) if down.any() else -1
    for i in range(P.shape[1]):                             # paths: one colour and dash pattern per unit
        col = UCOL[i // 3] + (1,)
        _dashed(cid, P[idx, i], r_trail, col, UDASH[i // 3])
        if i_loss >= 0:                                     # position at the link loss
            v = p.createVisualShape(p.GEOM_SPHERE, radius=1.7, rgbaColor=(1, 1, 1, 1), physicsClientId=cid)
            p.createMultiBody(0, -1, v, basePosition=list(P[i_loss, i]), physicsClientId=cid)
        _cyl(cid, [P[-1, i, 0], P[-1, i, 1], P[-1, i, 2] / 2], 0.12, P[-1, i, 2], (0.15, 0.15, 0.15, 1))
        V = P[-1, i] - P[-15, i]
        yaw = float(np.arctan2(V[1], V[0])) if np.linalg.norm(V[:2]) > 0.3 else np.pi / 2
        _quad(cid, list(P[-1, i]), yaw, col, k)


def frame_points(cfg, d):
    """Points that the view must contain: paths, sites, islands, the ROE band and the threat zone."""
    P = d['log_pos'].reshape(-1, 3)[::7]
    S = np.array([[x * CELL, y * CELL, 0] for x, y in cfg.sites])
    R = np.array([[(x + dx) * CELL, (y + dy) * CELL, 0] for (x0, x1, y0, y1) in cfg.obstacles + cfg.roe
                  for x, dx in ((x0, -0.5), (x1, 0.5)) for y, dy in ((y0, -0.5), (y1, 0.5))])
    tc = cfg.threat_centers[int(d['threat_loc'])]; r = cfg.threat_radius
    T = np.array([[(tc[0] + a) * CELL, (tc[1] + b) * CELL, 0] for a, b in ((r, 0), (-r, 0), (0, r), (0, -r))])
    return np.vstack([P, S, R, T])


def camera(cfg, W, H, pts=None, elev=32.0, azim=80.0, dist=2.6, zmax=46.0, margin=0.86):
    """View from the east (north to the right), with the field of view fitted to the frame around pts (default: the whole area)."""
    G = cfg.G * CELL
    box = pts if pts is not None else np.array([[x, y, z] for x in (-CELL / 2, G - CELL / 2)
                                                 for y in (-CELL / 2, G - CELL / 2) for z in (0, zmax)])
    tgt = np.array([G / 2 - CELL / 2, G / 2 - CELL / 2, zmax / 3]); fov = 30.0
    for _ in range(30):
        e, a = np.radians(elev), np.radians(azim)
        eye = tgt + dist * G * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
        view = p.computeViewMatrix(list(eye), list(tgt), [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(fov=fov, aspect=W / H, nearVal=5.0, farVal=3000.0)
        uv = project(view, proj, W, H, box)
        nx = uv[:, 0] / W * 2 - 1; ny = 1 - uv[:, 1] / H * 2
        cx, cy = (nx.max() + nx.min()) / 2, (ny.max() + ny.min()) / 2
        m = max((nx.max() - nx.min()) / 2, (ny.max() - ny.min()) / 2)
        fov = float(np.degrees(2 * np.arctan(np.tan(np.radians(fov) / 2) * m / margin)))
        # shift the target so that the area is centred in the frame
        R = np.array(view).reshape(4, 4).T[:3, :3]
        tgt = tgt + R.T @ np.array([cx * W / H, cy, 0.0]) * dist * G * np.tan(np.radians(fov) / 2) * 0.9
    return view, proj


def project(view, proj, W, H, X):
    """Pixel coordinates (u right, v down) of world points X (n, 3) in an image of W x H."""
    Vm = np.array(view).reshape(4, 4).T; Pm = np.array(proj).reshape(4, 4).T
    Xh = np.c_[np.atleast_2d(X), np.ones(len(np.atleast_2d(X)))]
    c = (Pm @ Vm @ Xh.T).T; n = c[:, :3] / c[:, 3:4]
    return np.c_[(n[:, 0] + 1) / 2 * W, (1 - n[:, 1]) / 2 * H]


def render(npz, out_png, W=1240, H=560, ss=2, meta_json=None, **cam):
    from icaif.sim import World
    from icaif.scenario import make
    cfg = World(make()).cfg
    d = np.load(npz, allow_pickle=True)
    cid = p.connect(p.DIRECT)
    build(cid, cfg, d)
    view, proj = camera(cfg, W, H, pts=frame_points(cfg, d), **cam)
    img = p.getCameraImage(W * ss, H * ss, view, proj, renderer=p.ER_TINY_RENDERER, shadow=1,
                           lightDirection=[-0.45, -0.75, 1.0], lightColor=[1, 1, 1], lightDistance=600,
                           lightAmbientCoeff=0.72, lightDiffuseCoeff=0.40, lightSpecularCoeff=0.0,
                           physicsClientId=cid)
    rgb = np.reshape(np.array(img[2], dtype=np.uint8), (H * ss, W * ss, 4))[:, :, :3]
    Image.fromarray(rgb).resize((W, H), Image.LANCZOS).save(out_png)
    p.disconnect(cid)
    meta = dict(W=W, H=H, view=list(view), proj=list(proj), cell=CELL)
    if meta_json:
        json.dump(meta, open(meta_json, 'w'))
    return meta


if __name__ == '__main__':
    render(sys.argv[1], sys.argv[2], meta_json=sys.argv[2].rsplit('.', 1)[0] + '.json')
