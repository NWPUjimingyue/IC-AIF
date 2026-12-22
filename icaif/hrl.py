"""Training of the FuN-inspired manager-worker baseline (REINFORCE with baseline + Adam)."""
import numpy as np
from .sim import run_batch, init_hrl_weights


def episode_return(o):
    return o['success'] * (1.0 - 0.3 * np.maximum(0, o['t_succ']) / 60.0) - 0.2 * o['losses'] / 12.0


def train_hrl(make, world, iters=80, B=256, lr=0.05, seed=100, log=None, cfg_kw=None):
    cfg_kw = cfg_kw or {}
    rng = np.random.default_rng(seed)
    w = init_hrl_weights(cfg_kw.get('hrl_feats', 8))
    m = np.zeros_like(w); v = np.zeros_like(w)
    b1, b2 = 0.9, 0.999
    hist = []
    for it in range(iters):
        lam = rng.choice([0.0, 0.01, 0.02, 0.03, 0.05, 0.08])
        po = rng.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        common = bool(rng.random() < 0.2)
        cfg = make(**dict(dict(lam=lam, p_out=po, link_common=common), **cfg_kw))
        o = run_batch(cfg, 'hrl', B=B, seed=int(rng.integers(1 << 30)), world=world, hrl_w=w, hrl_train=True)
        R = episode_return(o)
        A = (R - R.mean()) / (R.std() + 1e-8)
        g = (A[:, None] * o['hrl_grad']).mean(0)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** (it + 1)); vh = v / (1 - b2 ** (it + 1))
        w = w + lr * mh / (np.sqrt(vh) + 1e-8)
        hist.append((it, R.mean(), o['success'].mean()))
        if log is not None and it % 10 == 0:
            log(f"it {it:3d} R={R.mean():.3f} SR={o['success'].mean():.3f} w={np.round(w,2)}")
    return w, np.array(hist)
