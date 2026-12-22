"""Figures 3 to 7 of the manuscript, drawn from the saved results in results/ (vector PDF and PNG preview).

python -m icaif.figures [scenario theory results engineering links]

Fig. 3  scenario     search area and the paths of the teams in the scripted blackout
Fig. 4  theory       Theorem 1 (coordination threshold), Theorem 2 and Corollary 1 (holding error), Theorem 3 (shared outage)
Fig. 5  results      fleet size, commitment consensus, forgetting rate and intent precision in closed loop
Fig. 6  engineering  distributed co-simulation with flight dynamics, rendered in PyBullet
Fig. 7  links        measured cellular links of UAV flights
"""
import os
import re
import sys
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

from icaif import common as CM
from icaif.common import (J, key, wilson, ck, phi_a, cosim_rows, representative_episode, RES, TW, GAMMAS, FS_B, FS_S)
from icaif.sim import World
from icaif.scenario import make

# ------------------------------------------------------------------ style: deep palette, one marker per controller
NAVY, BRICK, OCHRE, CHAR = '#1F4E8C', '#9C2A22', '#B8650F', '#4A4A4A'
RAMP = ['#4A78B5', '#2A5895', '#183B6E', '#0A2042']      # ordinal parameters, mid to dark blue
GREYS = ['#707070', '#454545', '#1C1C1C']
COL = {'IC-AIF': NAVY, 'Fusion': BRICK, 'C-POMDP-FB': CHAR, 'Directive-FB': OCHRE}
MK = {'IC-AIF': 'o', 'Fusion': 's', 'C-POMDP-FB': 'D', 'Directive-FB': '^'}
LS = {'IC-AIF': '-', 'Fusion': '-', 'C-POMDP-FB': '-', 'Directive-FB': '-'}
INK, MID = '#111111', '#444444'
# teams: own colour and dash pattern
UCOL = [NAVY, OCHRE, '#7B3A6B', CHAR]
ULS = ['-', (0, (4, 1.2)), (0, (1.5, 1.0)), (0, (4, 1, 1, 1))]

mpl.rcParams.update({'legend.frameon': True, 'legend.fancybox': False,
                     'legend.framealpha': 1.0, 'legend.borderpad': 0.35, 'legend.borderaxespad': 0.4,
                     'axes.grid': True, 'grid.color': '#dcdcdc', 'grid.linewidth': 0.45, 'grid.linestyle': '-',
                     'legend.edgecolor': '#262626', 'axes.edgecolor': '#262626'})


def panel(ax, s, x=-0.02, y=1.05, ha='right'):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_B + 0.5, va='bottom', ha=ha)


def _finish(fig):
    """Engineering-plot conventions: framed legends with thin edges, dotted grid only on numeric axes."""
    for ax in fig.axes:
        if ax.name == '3d':
            continue
        if ax.images or ax.get_aspect() == 1.0 or ax.get_label() == '<colorbar>':
            ax.grid(False)
        else:
            for axis, labs in ((ax.xaxis, ax.get_xticklabels()), (ax.yaxis, ax.get_yticklabels())):
                if any(re.search('[A-Za-z]{3,}', t.get_text().replace('mathrm', '')) for t in labs):
                    axis.grid(False)
        leg = ax.get_legend()
        if leg is not None:
            leg.get_frame().set_linewidth(0.5)
    for ax in fig.axes:
        for lab in (ax.xaxis.label, ax.yaxis.label, ax.title) + ((ax.zaxis.label,) if ax.name == '3d' else ()):
            lab.set_text(cap(lab.get_text()))
        for t in ax.texts:
            t.set_text(cap(t.get_text()))
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                t.set_text(cap(t.get_text()))
        if ax.name != '3d':
            for axis, get, setl in ((ax.xaxis, ax.get_xticklabels, ax.set_xticklabels),
                                    (ax.yaxis, ax.get_yticklabels, ax.set_yticklabels)):
                labs = [t.get_text() for t in get()]
                if isinstance(axis.get_major_locator(), mpl.ticker.FixedLocator) and any(l[:1].islower() for l in labs):
                    setl([cap(l) for l in labs])
    for leg in fig.legends:
        leg.get_frame().set_linewidth(0.5)
        for t in leg.get_texts():
            t.set_text(cap(t.get_text()))


def cap(s):
    """Sentence case: capital first letter of a word label; symbols, numbers and panel letters stay as they are."""
    return s[0].upper() + s[1:] if s and s[0].islower() else s


# uniform geometry of the 2x2 full-width figures (inches): left margin L, column gap G, right margin R (colour bars),
# panel height h, bottom margin B, row gap V; every panel has the same plotting area and position in every figure
G22 = dict(L=0.66, G=0.80, R=0.12, h=1.45, B=0.46, V=0.66)      # one panel size (1.91 x 1.45 in) for every data figure


def grid22(legend=True, rows=2, h=None, top=None):
    L, Gp, Rm, h0, B, V = (G22[k] for k in ('L', 'G', 'R', 'h', 'B', 'V'))
    h = h or h0
    w = (TW - L - Gp - Rm) / 2
    H = B + rows * h + (rows - 1) * V + (top or (0.46 if legend else 0.24))
    fig = plt.figure(figsize=(TW, H))
    axs = [fig.add_axes([(L + c * (w + Gp)) / TW, (B + (rows - 1 - r) * (h + V)) / H, w / TW, h / H])
           for r in range(rows) for c in range(2)]
    return fig, axs


def block_center():
    """Horizontal centre of the panel block in figure coordinates (for the shared legend)."""
    return (G22['L'] + (TW - G22['R'])) / 2 / TW


def savefixed(fig, name, center=False):
    """Save with the fixed figure size (no tight cropping), so that panel geometry is identical across figures."""
    fig.canvas.draw()
    _finish(fig)
    W, H = fig.get_size_inches()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > W + 0.005 or bb.y1 > H + 0.005:
        print(f'  WARNING {name}: content outside the figure ({bb.x0:.2f}, {bb.y0:.2f}, {bb.x1:.2f}, {bb.y1:.2f})')
    print(f'  {name}: {W:.2f} x {H:.2f} in, fixed layout; content {bb.x0:.2f}-{bb.x1:.2f} in', flush=True)
    dx = ((W - bb.x1) - bb.x0) / 2 / W          # centre the content; panel sizes stay fixed
    if center and abs(dx) > 1e-4:
        for ax in fig.axes:
            if ax.get_axes_locator() is not None:
                continue
            p = ax.get_position(); ax.set_position([p.x0 + dx, p.y0, p.width, p.height])
        for lg in fig.legends:
            b_ = lg.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            lg.set_bbox_to_anchor((b_.x0 + dx, b_.y0, b_.width, b_.height), transform=fig.transFigure)
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
        print(f'  {name}: centred, content {bb.x0:.2f}-{bb.x1:.2f} in')
    with mpl.rc_context({'savefig.bbox': 'standard'}):
        fig.savefig(os.path.join(CM.OUT, name + '.pdf'))
        fig.savefig(os.path.join(CM.OUT, name + '.png'), dpi=200)
    if CM.CHECK is not None:
        CM.CHECK(fig, name, W)
    plt.close(fig)


def ctr_line(ax, x, y, n, e=None, label=True):
    big = n == 'IC-AIF'
    kw = dict(color=COL[n], marker=MK[n], ls=LS[n], lw=1.35 if big else 1.0, ms=3.8 if big else 3.2,
              mfc=COL[n], mec=COL[n], mew=0.8,
              label=n if label else None, zorder=5 if big else 3)
    if e is None:
        ax.plot(x, y, **kw)
    else:
        ax.errorbar(x, y, yerr=e, capsize=1.8, elinewidth=0.8, **kw)


def ctr_handles(names):
    return [Line2D([], [], color=COL[n], marker=MK[n], ls=LS[n], lw=1.1, ms=3.4,
                   mfc=COL[n] if n not in ('Directive', 'C-POMDP', 'Indep-AIF') else 'white', mec=COL[n], label=n)
            for n in names]


def ylim_nice(ax, ys, step=0.05, pad=0.012, top=None):
    lo = np.floor((np.nanmin(ys) - pad) / step) * step; hi = np.ceil((np.nanmax(ys) + pad) / step) * step
    ax.set_ylim(lo, hi if top is None else top)


# =================================================================================== Fig. 4: analytical results
def fig_theory():
    from icaif.scenario import tuned
    from scipy.stats import binom
    T = J('theory'); G = J('expG'); tm = tuned('IC-AIF')
    nu = 0.03 + tm['lam_int_extra']; phi = tm['c_follow']; K = 6
    fig, (a1, a2, a3, a4) = grid22(legend=False)
    # (a) Theorem 1: break-even accuracy of the intent versus the size of the force, with the Chernoff bounds
    ax = a1; ps = 0.7; Ns = np.arange(10, 101, 10); Nc = np.linspace(10, 100, 200)
    kl = lambda f, p: f * np.log(f / p) + (1 - f) * np.log((1 - f) / (1 - p))
    FS = [(0.5, RAMP[0], 'v', '-.'), (0.6, RAMP[1], 'D', '--'), (0.8, RAMP[2], 'o', '-'), (0.9, RAMP[3], 's', ':')]
    for f, c, mk, ls in FS:
        psi = np.array([binom.sf(int(round(f * N)) - 1, N, ps) for N in Ns])
        ch = np.exp(-Nc * kl(f, ps))
        ax.plot(Nc, ch if f > ps else 1 - ch, color=c, lw=0.8, ls=(0, (1.2, 1.2)), zorder=2)
        ax.plot(Ns, psi, color=c, ls=ls, lw=1.2, marker=mk, ms=3.2, mfc='white' if f < ps else c, mec=c, mew=0.8,
                label=f'$f={f:g}$', zorder=3)
        bad = [N for N, v in zip(Ns, psi) if (v > np.exp(-N * kl(f, ps)) + 1e-15 if f > ps else 1 - v > np.exp(-N * kl(f, ps)) + 1e-15)]
        print(f'  Fig. 4(a): f={f}: Psi at N=10/50/100 {psi[0]:.3g}/{psi[4]:.3g}/{psi[-1]:.3g}; Chernoff violations {bad}')
    ax.plot([], [], color=INK, lw=0.8, ls=(0, (1.2, 1.2)), label='Chernoff bound')
    ax.set_yscale('log'); ax.minorticks_off(); ax.set_xlim(5, 105); ax.set_ylim(3e-10, 4)
    ax.set_yticks([1e-9, 1e-6, 1e-3, 1]); ax.set_yticklabels([r'$10^{-9}$', r'$10^{-6}$', r'$10^{-3}$', '1'])
    ax.set_xticks([10, 25, 50, 75, 100])
    ax.set_xlabel(r'Number of agents $N$'); ax.set_ylabel(r'Break-even accuracy $\Psi_{N,m}(p_{\mathrm{s}})$')
    ax.legend(loc='lower left', ncol=2, fontsize=FS_S, handlelength=1.6, columnspacing=0.7, borderaxespad=0.25,
              handletextpad=0.35, labelspacing=0.15)
    panel(ax, '(a)')
    # (b) Theorem 2: holding error versus forgetting rate
    ax = a2; C = T['calib']; ratio = np.array(C['ratio'])
    ax.plot(ratio, C['gap_bound'], color=COL['IC-AIF'], lw=1.4, label=r'bound $D(\xi)$')
    ax.plot(ratio[::2], np.array(C['gap_mc'])[::2], 'o', color=COL['IC-AIF'], ms=3.4, mfc='white', mew=0.9, label='Monte Carlo')
    ax.axhline(C['timeout']['floor'], color=BRICK, lw=1.0, ls=(0, (4, 1.6)), label='timeout floor')
    ax.axhline(1.0, color=INK, lw=1.0, ls=(0, (1.2, 1.2)), label='accumulating')
    ax.axvline(1.0, color=MID, lw=0.6, ls=(0, (3, 2)))
    ax.text(1.1, 0.62, r'$\nu=\lambda$', fontsize=FS_S, ha='left', va='bottom', color=MID)
    ax.set_xscale('log'); ax.minorticks_off(); ax.set_xlim(0.045, 22); ax.set_ylim(0, 1.45)
    ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10'])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r'Rate ratio $\nu/\lambda$'); ax.set_ylabel(r'Holding error $\mathcal{E}_w$')
    ax.set_yticklabels(['0', '0.25', '0.50', '0.75', '1.00'])
    ax.legend(loc='upper center', ncol=2, fontsize=FS_S, handlelength=1.6, columnspacing=0.6, borderaxespad=0.25,
              handletextpad=0.4)
    panel(ax, '(b)')
    # (c) Corollary 1: worst-case holding error over an interval of volatilities versus the forgetting rate
    ax = a3; lam0 = 0.03; k0 = -np.log(1 - K * lam0 / (K - 1)); tau = np.arange(0, 4000)
    xr = np.exp(np.linspace(np.log(0.1), np.log(10), 161))
    RH = [(1.0, RAMP[0], '-'), (4.0, RAMP[1], '--'), (9.0, RAMP[2], '-.'), (19.4, RAMP[3], ':')]
    for rho, c, ls in RH:
        k1, k2 = k0 / np.sqrt(rho), k0 * np.sqrt(rho)
        kl_ = np.exp(np.linspace(np.log(k1), np.log(k2), 60 if rho > 1 else 1))
        wc = np.array([max(np.max(np.abs(np.exp(-x * k0 * tau) - np.exp(-kk * tau))) for kk in kl_) for x in xr])
        Dm = (1 - 1 / np.sqrt(rho)) * np.sqrt(rho) ** (-1 / (np.sqrt(rho) - 1)) if rho > 1 else 0.0
        ax.plot(xr, wc, color=c, ls=ls, lw=1.3, label=fr'$\Lambda={rho:g}$')
        ax.plot([1.0], [Dm], 'o', color=c, ms=3.6, mfc='white', mew=1.0, zorder=4)
        print(f'  Fig. 4(c): Lambda={rho}: min of exact worst case {wc.min():.3f} at x={xr[wc.argmin()]:.3f}; D(sqrt Lambda)={Dm:.3f}')
    r1 = np.exp(-k0 / np.sqrt(19.4))
    ax.axhline(r1 / (1 + r1), color=BRICK, lw=1.0, ls=(0, (4, 1.6)), label='timeout floor')
    ax.set_xscale('log'); ax.minorticks_off(); ax.set_xlim(0.085, 11.5); ax.set_ylim(0, 1.45)
    ax.set_xticks([0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0.1', '0.3', '1', '3', '10'])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0', '0.25', '0.50', '0.75', '1.00'])
    ax.set_xlabel(r'Rate ratio $\mu_\nu/\sqrt{\mu_{\lambda_1}\mu_{\lambda_2}}$')
    ax.set_ylabel(r'Worst-case holding error')
    ax.legend(loc='upper center', ncol=3, fontsize=FS_S, handlelength=1.5, columnspacing=0.45, borderaxespad=0.25,
              handletextpad=0.3)
    panel(ax, '(c)')
    # (d) Theorem 3 on a synthetic shared outage: belief in the stale intent under the product, the per-step rule
    #     with and without forgetting, with the bound of part (i) and the floor of part (ii)
    ax = a4; Sh = J('theory_shared'); ta = np.array(Sh['tau'])
    ax.plot(ta, Sh['mc_mean'], color=COL['IC-AIF'], lw=1.4, label='product, mean')
    ax.plot(ta, Sh['mc_max'], color=COL['IC-AIF'], lw=1.0, ls=(0, (4, 1.6)), label='product, max')
    ax.plot(ta, Sh['bound'], color=INK, lw=1.1, ls=(0, (1.2, 1.2)), label='bound (i)')
    ax.plot(ta, Sh['ps_min'], color=BRICK, lw=1.2, marker='s', ms=2.6, markevery=5, mfc='white', mew=0.7,
            label=r'per-step, min')
    ax.axhline(Sh['floor'], color=BRICK, lw=0.9, ls=(0, (3, 2)), label='floor (ii)')
    ax.plot(ta, Sh['ps0_mean'], color=CHAR, lw=1.1, ls='-.', label=r'per-step, $\nu=0$')
    print(f"  Fig. 4(d): per-step nu=0 mean {Sh['ps0_mean'][5]:.3f} at 5; per-step nu min {min(Sh['ps_min']):.3f}; floor "
          f"{Sh['floor']:.3f}; product mean at 20/40 {Sh['mc_mean'][20]:.3f}/{Sh['mc_mean'][40]:.3f}; "
          f"max-bound largest {max(np.array(Sh['mc_max']) - np.array(Sh['bound'])):.4f}")
    ax.set_xlim(0, 40); ax.set_ylim(0, 1.05); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r'Age of the outage $\tau$ (steps)'); ax.set_ylabel(r'Belief in stale intent $\tilde q(\bar\iota)$')
    ax.legend(loc='lower left', fontsize=FS_S, handlelength=1.7, borderaxespad=0.25, ncol=2, labelspacing=0.12,
              borderpad=0.3, columnspacing=0.6, handletextpad=0.4)
    panel(ax, '(d)')
    savefixed(fig, 'fig_theory')
    # numbers quoted in the text: Lemma 3(i) Monte Carlo and Lemma 2(i) on the scripted blackout
    rng = np.random.default_rng(3); dev = 0.0
    for nuv in (0.01, nu, 0.15):
        for aa_ in range(0, 61, 6):
            M = 60000; io = rng.integers(0, K, M); held = io.copy()
            for _ in range(aa_):
                sw = rng.random(M) < nuv; held = np.where(sw, (held + rng.integers(1, K, M)) % K, held)
            fol = rng.random(M) < phi
            cv = np.where(fol, held, (held + rng.integers(1, K, M)) % K)
            dev = max(dev, abs((cv == io).mean() - float(phi_a(phi, nuv, aa_))))
    s_no = np.array(G['series']['IC-AIF w/o N']['q_old']); r = 1 - K / (K - 1) * nu; q0 = s_no[13]; tt = np.arange(14, 35)
    pred = 1 / 6 + (q0 - 1 / 6) * r ** (tt - 13)
    print(f'  Lemma 3(i) Monte Carlo max deviation {dev:.4f}; Lemma 2(i) blackout max deviation '
          f'{np.max(np.abs(s_no[tt] - pred)):.3f}; accumulating belief {min(G["series"]["IC-AIF (accumulating belief)"]["q_old"][14:34]):.3f}'
          f'-{max(G["series"]["IC-AIF (accumulating belief)"]["q_old"][14:34]):.3f}')


# =================================================================================== Fig. 3: scenario
def draw_map(ax, W, threat=None, labels=True, candidates=True):
    n = W.cfg.G
    ax.set_aspect('equal'); ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.5, n - 0.5)
    for (x0, x1, y0, y1) in W.cfg.obstacles:
        ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0 + 1, y1 - y0 + 1, fc='#7d7b77', ec='#3d3c3a', lw=0.5))
    for (x0, x1, y0, y1) in W.cfg.roe:
        ax.add_patch(Rectangle((x0 - .5, y0 - .5), x1 - x0 + 1, y1 - y0 + 1, fc='white', ec=BRICK, lw=0.7, hatch='/////'))
    r = W.cfg.threat_radius
    for j, (cx, cy) in enumerate(W.cfg.threat_centers):
        if threat is not None and j == threat:
            ax.add_patch(Rectangle((cx - r - .5, cy - r - .5), 2 * r + 1, 2 * r + 1, fc='none', ec=BRICK, lw=0.9,
                                   hatch='xxxx'))
        elif candidates:
            ax.add_patch(Rectangle((cx - r - .5, cy - r - .5), 2 * r + 1, 2 * r + 1, fc='none', ec=BRICK, lw=0.5,
                                   ls=(0, (2, 1.5))))
    for k, (sx, sy) in enumerate(W.cfg.sites):
        mk = '*' if k == 3 else ('X' if k == 2 else 'o')
        ax.plot(sx, sy, marker=mk, ms=7.5 if k == 3 else 4.6, mfc=INK if k in (2, 3) else 'white', mec=INK, mew=0.7, ls='none',
                zorder=6)
        if labels:
            dx = -2.6 if sx > 24 else 0.9
            dy = -2.4 if k == 4 else 0.8
            ax.text(sx + dx, sy + dy, f'$S_{k + 1}$', fontsize=FS_S, zorder=7)
    ax.set_xticks([0, 10, 20, 29]); ax.set_yticks([0, 10, 20, 29])


def fig_scenario():
    """Search area and the scripted blackout under three controllers: one path per team (centroid of its vehicles)."""
    W = World(make()); e, tr = representative_episode()
    T_LOSS = 15
    # four equal square maps and a legend column that together fill the text width: tick labels on the outer edges
    # only, and the letter of each panel at the left end of its title line
    Gp, Vp, Tm, Ly, Xt, Gl, Lw = 0.12, 0.27, 0.22, 0.27, 0.20, 0.10, 1.30
    w = (TW - Ly - Gp - Gl - Lw) / 2
    x0 = Ly; Bm = Xt; H = Bm + 2 * w + Vp + Tm
    fig = plt.figure(figsize=(TW, H))
    axs = [fig.add_axes([(x0 + c * (w + Gp)) / TW, (Bm + (1 - r) * (w + Vp)) / H, w / TW, w / H])
           for r in range(2) for c in range(2)]
    lett = lambda ax, s: ax.text(0.01, 1.018, s, transform=ax.transAxes, fontsize=FS_B + 0.5, ha='left', va='bottom')
    ax = axs[0]; draw_map(ax, W)
    for u, (x, y) in enumerate(W.cfg.unit_starts):
        ax.plot([x - 1, x, x + 1], [y, y, y], 'o', ms=2.8, color=UCOL[u])
        ax.text(x, y + 1.7, f'$u_{u + 1}$', fontsize=FS_S, ha='center', color=INK)
    ax.set_title('Search area', fontsize=FS_B, loc='center', pad=3); lett(ax, '(a)')
    for ax, (nm, ttl, lab) in zip(axs[1:], [('IC-AIF', 'IC-AIF', '(b)'), ('Directive-FB', 'Directive-FB', '(c)'),
                                             ('Directive', 'Directive without fallback', '(d)')]):
        d = tr[nm]; traj = d['pos'][:, e, :].astype(int); ts = int(d['t_succ'][e])
        draw_map(ax, W, threat=int(d['threat_loc'][e]), labels=False, candidates=False)
        T_end = ts if ts > 0 else traj.shape[0]
        lk = d['link'][:, e, :]
        for u in range(traj.shape[1] // 3):
            idx = slice(3 * u, 3 * u + 3)
            cx = W.xs[traj[:T_end, idx]].mean(axis=1); cy = W.ys[traj[:T_end, idx]].mean(axis=1)
            ax.plot(cx, cy, color=UCOL[u], ls=ULS[u], lw=1.0, zorder=4)
            ax.plot(cx[0], cy[0], 'o', ms=2.6, color=UCOL[u], zorder=5)
            i_loss = int(np.where(lk[:, u] == 0)[0][0])                 # first step without a link (t = index + 1)
            up = np.where(lk[i_loss:, u] > 0)[0]
            i_back = i_loss + int(up[0]) if len(up) else None         # this team's own restoration step
            if T_end > i_loss:
                ax.plot(cx[i_loss], cy[i_loss], '^', ms=3.8, mfc='white', mec=UCOL[u], mew=0.9, zorder=7)
            if i_back is not None and T_end > i_back:
                ox, oy = ((-0.55, 0.55), (0.55, 0.55), (-0.55, -0.55), (0.55, -0.55))[u]
                ax.plot(cx[i_back] + ox, cy[i_back] + oy, 's', ms=3.4, mfc='white', mec=UCOL[u], mew=0.9, zorder=5)
            print(f'    {ttl} u{u + 1}: link lost t={i_loss + 1}, restored t={(i_back + 1) if i_back is not None else None}')
        print(f'  {ttl}: success at t={T_end}' if ts > 0 else f'  {ttl}: no success')
        ax.set_title(ttl, fontsize=FS_B, loc='center', pad=3); lett(ax, lab)
        if ax in (axs[1], axs[3]):
            ax.set_yticklabels([])
    axs[0].set_xticklabels([]); axs[1].set_xticklabels([])
    h = [Line2D([], [], color=UCOL[u], ls=ULS[u], lw=1.1, label=f'team $u_{u + 1}$') for u in range(4)]
    h += [Line2D([], [], marker='^', mfc='white', mec=INK, mew=0.9, ms=3.8, ls='none', label=f'links lost ($t={T_LOSS}$)'),
          Line2D([], [], marker='s', mfc='white', mec=INK, mew=0.9, ms=3.4, ls='none', label='link restored'),
          Patch(fc='#7d7b77', ec='#3d3c3a', lw=0.5, label='island'),
          Patch(fc='white', ec=BRICK, hatch='/////', lw=0.7, label='restricted cells'),
          Patch(fc='none', ec=BRICK, ls='--', lw=0.6, label='hazard candidate'),
          Patch(fc='none', ec=BRICK, hatch='xxxx', lw=0.9, label='pop-up hazard'),
          Line2D([], [], marker='X', mfc=INK, mec=INK, ls='none', ms=5, label='initial target $S_3$'),
          Line2D([], [], marker='*', mfc=INK, mec=INK, ms=7.5, ls='none', label='relocated target $S_4$')]
    fig.legend(handles=h, loc='center left', ncol=1, fontsize=FS_S, handlelength=1.8, labelspacing=1.55,
               bbox_to_anchor=((x0 + 2 * w + Gp + Gl) / TW, (Bm + w + Vp / 2) / H), borderaxespad=0.0)
    print(f'  Fig. 3: maps {w:.2f} in, figure {TW:.2f} x {H:.2f} in')
    savefixed(fig, 'fig_scenario', center=False)


# =================================================================================== Fig. 6: co-simulation
CS_CTR = ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB']
CS_COND = [('blackout', 'scripted blackout'), ('nominal', r'$p_{\mathrm{out}}=0.3$'), ('severe', r'$p_{\mathrm{out}}=0.6$')]


def fig_engineering(sub='cosim'):
    """Distributed co-simulation with flight dynamics: (a) PyBullet rendering of the scripted blackout, (b) admissible
    success of the co-simulation and of the decision layer. Two further panels, removed before saving, print the
    distance of every team to the target and the disagreement by run quartile quoted in the text."""
    from icaif import render_cosim as RCm
    import matplotlib.patheffects as pe
    fig, (a1, a2) = grid22(rows=1, top=0.56)
    a3, a4 = fig.add_axes([0, 0, 0.01, 0.01]), fig.add_axes([0, 0, 0.01, 0.01])   # drawn for the printed numbers only
    Wf, Hf = fig.get_size_inches()             # the rendering keeps the size of panel (b), as in every other figure
    rows = cosim_rows(sub); W = World(make())
    # (a) PyBullet rendering of one scripted blackout with IC-AIF in the co-simulation
    cand = [r for r in rows if r['controller'] == 'IC-AIF' and r['cond'] == 'blackout' and r['success'] > 0]
    r0 = sorted(cand, key=lambda r: abs(r['t_succ'] - np.median([c['t_succ'] for c in cand])))[0]
    npz = os.path.join(RES, sub, f"blackout_IC-AIF_{r0['seed']}.npz")
    pa = a1.get_position(); dpi_r = 600; f = dpi_r / 400
    Wp, Hp = int(round(pa.width * Wf * dpi_r)), int(round(pa.height * Hf * dpi_r))
    png = os.path.join(RES, sub, 'render_blackout_IC-AIF.png')
    meta = RCm.render(npz, png, W=Wp, H=Hp, elev=44.0, margin=0.90)
    ax = a1
    ax.imshow(plt.imread(png), interpolation='none'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color(INK)
    prj = lambda X: RCm.project(meta['view'], meta['proj'], Wp, Hp, np.atleast_2d(X))[0]
    Lc = RCm.CELL; halo = [pe.withStroke(linewidth=1.6, foreground='white')]
    lab = dict(color=INK, fontsize=FS_S, ha='center', va='bottom', path_effects=halo)
    for j, (sx, sy) in enumerate(W.cfg.sites):
        u, v = prj([sx * Lc, sy * Lc, 4.0])
        if v < 45 * f:
            ax.text(u + 12 * f, v, f'$S_{j + 1}$', **dict(lab, ha='left', va='center'))
        else:
            ax.text(u, v - 6 * f, f'$S_{j + 1}$', **lab)
    (rx0, rx1, ry0, ry1), = W.cfg.roe
    u, v = prj([(rx1 + 0.5) * Lc, (ry0 + ry1) / 2 * Lc, 0]); ax.text(u + 4 * f, v, 'restricted\nband', **dict(lab, ha='left', va='center', linespacing=0.95))
    d = np.load(npz); tc = W.cfg.threat_centers[int(d['threat_loc'])]
    u, v = prj([tc[0] * Lc, (tc[1] - W.cfg.threat_radius) * Lc, 0]); ax.text(u, v + 14 * f, 'hazard', **dict(lab, va='top'))
    P = d['log_pos']
    for un in range(4):                                               # label each team above its start point
        u, v = prj(P[0, 3 * un:3 * un + 3].mean(0)); ax.text(u, v - 9 * f, f'$u_{un + 1}$', **lab)
    best = None                                                       # 30 m scale bar on the ground, near the lower right
    for xc in np.arange(20.0, 34.0, 0.5):
        for yc in np.arange(0.0, 30.0, 0.5):
            (q0, w0), (q1, w1) = prj([xc * Lc, yc * Lc, 0.0]), prj([xc * Lc, (yc + 30.0 / Lc) * Lc, 0.0])
            if min(q0, q1) < 0.04 * Wp or max(q0, q1) > 0.95 * Wp or max(w0, w1) > 0.95 * Hp or min(w0, w1) < 0.80 * Hp:
                continue
            dd = ((q0 + q1) / 2 - 0.89 * Wp) ** 2 + ((w0 + w1) / 2 - 0.94 * Hp) ** 2
            if best is None or dd < best[0]:
                best = (dd, xc * Lc, yc * Lc)
    x0w, y0w = best[1], best[2]
    (u0, v0), (u1, v1) = prj([x0w, y0w, 0.0]), prj([x0w, y0w + 30.0, 0.0])
    ax.plot([u0, u1], [v0, v1], color=INK, lw=1.6, solid_capstyle='butt', path_effects=halo, zorder=6)
    for uu, vv in ((u0, v0), (u1, v1)):
        ax.plot([uu, uu], [vv - 5 * f, vv + 5 * f], color=INK, lw=0.9, zorder=6)
    ax.text((u0 + u1) / 2, min(v0, v1) - 7 * f, '30 m', **lab)
    ax.set_xlim(0, Wp); ax.set_ylim(Hp, 0)
    panel(ax, '(a)')
    hu = [Line2D([], [], color=UCOL[u], ls=ULS[u], lw=1.1, label=f'team $u_{u + 1}$') for u in range(4)]
    hu.append(Line2D([], [], marker='o', ls='none', ms=3.6, mfc='white', mec=INK, mew=0.8, label='link loss'))
    fig.legend(handles=hu, loc='upper center', ncol=3, bbox_to_anchor=(pa.x0 + pa.width / 2, 1.0), fontsize=FS_S,
               handlelength=2.2, columnspacing=0.9, labelspacing=0.2, borderaxespad=0.1)
    # (b) admissible success, co-simulation (filled, 95% Wilson intervals) and decision layer on the same seeds (open)
    ax = a2
    for ci, (cond, _) in enumerate(CS_COND):
        for j, n in enumerate(CS_CTR):
            rr = [r for r in rows if r['controller'] == n and r['cond'] == cond]
            x = ci + (j - 1.5) * 0.21; k = sum(r['success'] > 0 and r['roe'] == 0 for r in rr); nn = len(rr)
            lo, hi = wilson(k, nn)
            ax.errorbar(x - 0.04, k / nn, yerr=[[k / nn - lo], [hi - k / nn]], fmt=MK[n], color=COL[n], ms=3.4, lw=0.8,
                        capsize=1.4, mfc=COL[n], mec=COL[n], zorder=4)
            kr = sum(r['ref']['success'] > 0 and r['ref']['roe'] == 0 for r in rr)
            ax.plot(x + 0.055, kr / nn, MK[n], ms=3.4, mfc='white', mec=COL[n], mew=0.8, zorder=5)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Scripted blackout', r'$p_{\mathrm{out}}=0.3$', r'$p_{\mathrm{out}}=0.6$'])
    ax.tick_params(axis='x', length=0); ax.set_xlim(-0.5, 2.5)
    for v in (0.5, 1.5):
        ax.axvline(v, color='#bdbdbd', lw=0.5, zorder=0)
    ax.set_ylim(0.44, 1.04); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_ylabel('Admissible success rate')
    hs = [Line2D([], [], marker='o', color=MID, ls='none', ms=3.4, label='co-simulation'),
          Line2D([], [], marker='o', color=MID, mfc='white', ls='none', ms=3.4, mew=0.8, label='decision layer')]
    ax.legend(handles=hs, loc='lower center', ncol=2, fontsize=FS_S, handlelength=1.0, borderaxespad=0.25,
              columnspacing=0.8, handletextpad=0.3)
    panel(ax, '(b)')
    pb = a2.get_position()
    fig.legend(handles=ctr_handles(CS_CTR), loc='upper center', ncol=2, bbox_to_anchor=(pb.x0 + pb.width / 2, 1.0),
               fontsize=FS_S, columnspacing=1.0, handlelength=2.2, labelspacing=0.2, borderaxespad=0.1)
    # (c) distance of the centroid of every team to the current target in the rendered run
    ax = a3; d = np.load(npz); Lc = RCm.CELL; step = 2.5
    tt = d['log_t'] / step; P = d['log_pos']; th = d['theta']
    site = np.array(W.cfg.sites, float) * Lc
    obj = site[th[np.clip(np.floor(tt).astype(int), 0, len(th) - 1)]]
    for un in range(4):
        cen = P[:, 3 * un:3 * un + 3, :2].mean(1)
        ax.plot(tt, np.hypot(*(cen - obj).T), color=UCOL[un], ls=ULS[un], lw=1.1)
    for tv, lb in ((15, 'links lost'), (17, 'target moves')):
        ax.axvline(tv, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.text(15 - 0.4, 0.975, 'links lost', transform=ax.get_xaxis_transform(), ha='right', va='top', fontsize=FS_S)
    ax.text(17 + 0.4, 0.975, 'target moves', transform=ax.get_xaxis_transform(), ha='left', va='top', fontsize=FS_S)
    ax.axhline(Lc * np.sqrt(2), color=MID, lw=0.6, ls=(0, (1, 1.5)))
    ts = int(json.loads(str(d['res']))['t_succ'])
    ax.set_xlim(0, ts + 0.5); ax.set_ylim(-6, 205); ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xlabel(r'Decision step $t$'); ax.set_ylabel('Distance to target (m)'); panel(ax, '(c)')
    # (d) disagreement between co-simulation and decision layer by quartile of the late-message share and of the
    #     waypoint error of a run (95% Wilson intervals)
    ax = a4
    ok = np.array([r['success'] > 0 for r in rows]); ref = np.array([r['ref']['success'] > 0 for r in rows]); dis = ok != ref
    msgs = np.array([r['msgs_down'] + r['msgs_up'] for r in rows], float)
    feats = ((np.array([r['late_down'] + r['late_up'] for r in rows], float) / np.maximum(1, msgs), 'late-message share',
              'o', '-', COL['IC-AIF']),
             (np.array([r['track_p95'] for r in rows], float), 'waypoint error', 's', (0, (4, 1.6)), COL['Directive-FB']))
    for j, (x, lb, mk, ls, c) in enumerate(feats):
        g = np.digitize(x, np.quantile(x, [0.25, 0.5, 0.75]))
        k = np.array([dis[g == i].sum() for i in range(4)]); n = np.array([(g == i).sum() for i in range(4)])
        lo, hi = np.array([wilson(k_, n_) for k_, n_ in zip(k, n)]).T
        xs = np.arange(4) + (j - 0.5) * 0.12
        ax.errorbar(xs, k / n, yerr=[k / n - lo, hi - k / n], color=c, marker=mk, ls=ls, lw=1.0, ms=3.6,
                    mfc=c if j == 0 else 'white', mec=c, mew=0.8, capsize=1.6, elinewidth=0.8, label=lb)
    ax.set_xticks(range(4)); ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4']); ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(0, 0.36); ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel('Quartile of the run'); ax.set_ylabel('Disagreement rate')
    ax.legend(loc='upper left', fontsize=FS_S, handlelength=2.0, borderaxespad=0.25, labelspacing=0.2)
    panel(ax, '(d)')
    fig.delaxes(a3); fig.delaxes(a4)
    savefixed(fig, 'fig_engineering')


# =================================================================================== Fig. 7: measured links
def fig_links():
    """Measured cellular links of UAV flights in two panels: (a) RSRQ of the serving cell in one flight at 65 m and
    one at 125 m with the outage threshold and the decision steps in outage, (b) admissible success under the
    measured links versus the flight height."""
    from icaif.linktrace import RSRQ_MIN, STEP_S
    fig, (a1, a2) = grid22(rows=1, top=0.56)
    Lt = np.load(os.path.join(RES, 'linktrace.npz'), allow_pickle=False)
    ax = a1
    FL = [('R1-65-2', '65 m', INK, '-', 'o'), ('R2-125-1', '125 m', '#666666', (0, (4, 1.6)), 'x')]
    rmax = -np.inf
    for j, (f, lb, c, ls, mk) in enumerate(FL):
        r = Lt['rsrq|' + f]; t = np.arange(len(r)); rmax = max(rmax, float(np.nanmax(r)))
        ax.plot(t, r, color=c, ls=ls, lw=0.9, label=f'flight at {lb}')
        idx = np.arange(0, len(r), STEP_S).astype(int); down = r[idx] < RSRQ_MIN
        ax.plot(idx[down], np.full(down.sum(), -22.6 - 1.2 * j), mk, color=c, ms=2.2, mew=0.6, mfc='none' if mk == 'o' else c)
    ax.axhline(RSRQ_MIN, color=INK, lw=0.7, ls=(0, (3, 2)))
    print(f'  Fig. 7(a): largest RSRQ {rmax:.1f} dB')
    ax.set_xlim(-8, 608); ax.set_ylim(-25.3, rmax + 1.5); ax.set_yticks([-20, -15, -10, -5])
    ax.set_xlabel('Flight time (s)'); ax.set_ylabel('RSRQ (dB)')
    panel(ax, '(a)')
    pa = a1.get_position()                    # legend in the band above the panel, as for panel (b)
    fig.legend(handles=ax.get_legend_handles_labels()[0], loc='upper center', ncol=1,
               bbox_to_anchor=(pa.x0 + pa.width / 2, 1.0), fontsize=FS_S, handlelength=2.2, borderaxespad=0.1,
               labelspacing=0.2)
    dlt = J('expLT'); Hs = [65, 85, 105, 125]
    ax = a2
    for g_, (U, cm) in enumerate(((4, False), (6, True))):
        base = g_ * 5
        for i_, n in enumerate(CS_CTR):
            ys = np.array([dlt[key('LT', n, U, h, cm)]['adm'][0] for h in Hs])
            es = np.array([dlt[key('LT', n, U, h, cm)]['adm'][1] for h in Hs])
            ctr_line(ax, base + np.arange(4) + (i_ - 1.5) * 0.09, ys, n, es)
    ax.axvline(4, color=MID, lw=0.6, zorder=0)
    ax.set_xticks(list(range(4)) + list(range(5, 9))); ax.set_xticklabels([str(h) for h in Hs] * 2)
    ax.set_xlim(-0.5, 8.5); ax.set_ylim(0.88, 0.99); ax.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96, 0.98])
    for g_, lb in enumerate(('four teams,\nindependent', 'six teams,\nshared')):
        ax.text(g_ * 5 + 1.5, 0.97, lb, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=FS_S)
    ax.set_xlabel('Flight height (m)'); ax.set_ylabel('Admissible success rate'); panel(ax, '(b)')
    pb = a2.get_position()
    fig.legend(handles=ctr_handles(CS_CTR), loc='upper center', ncol=2, bbox_to_anchor=(pb.x0 + pb.width / 2, 1.0),
               fontsize=FS_S, columnspacing=1.0, handlelength=2.0, borderaxespad=0.1, labelspacing=0.2)
    savefixed(fig, 'fig_links')


CTR4 = ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB']


# =================================================================================== Fig. 5: closed-loop results


def p_force(ax, common):
    I = J('expI'); Us = [2, 4, 6, 8]; ally = []
    for n in CTR4:
        y = [I[key('I', n, U, common)]['adm'][0] for U in Us]; e = [I[key('I', n, U, common)]['adm'][1] for U in Us]
        ctr_line(ax, np.array(Us) + {'IC-AIF': 0, 'Fusion': -0.08, 'C-POMDP-FB': 0.08, 'Directive-FB': 0.16}[n], y, n, e=e)
        ally += list(np.array(y) - np.array(e)) + list(np.array(y) + np.array(e))
    ax.set_xticks(Us); ax.set_xlim(1.6, 8.5); ylim_nice(ax, ally, step=0.05, pad=0.005)
    ax.set_xlabel(r'Number of teams $U$')
    ax.set_ylabel('Admissible success rate')


def p_ridge(ax):
    S = J('expS')
    from icaif.experiments import NU_GRID
    x = np.array(NU_GRID) / 0.03
    rows = [(0.5, GREYS[0], 'v', (0, (4, 1.6)), r'$\gamma=0.5$'), (2.0, GREYS[1], 's', '-.', r'$\gamma=2$'),
            (4.0, GREYS[2], 'D', (0, (1.2, 1.2)), r'$\gamma=4$'), ('cal', NAVY, 'o', '-', 'leader rule')]
    for g, c, mk, ls, lb in rows:
        y = np.array([S[key('S2', li, 0.3, g)]['adm'][0] for li in NU_GRID])
        e = np.array([S[key('S2', li, 0.3, g)]['adm'][1] for li in NU_GRID])
        big = g == 'cal'
        ax.errorbar(x, y, yerr=e, color=c, ls=ls, marker=mk, ms=3.4 if big else 3.0, lw=1.35 if big else 1.0, mfc=c,
                    mec=c, elinewidth=0.6, capsize=1.2, label=lb, zorder=4 if big else 3)
    ax.axvline(1.0, color=MID, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xscale('symlog', linthresh=0.067, linscale=0.35); ax.minorticks_off()
    ax.set_xlim(-0.004, 34); ax.set_xticks([0, 0.1, 1, 10]); ax.set_xticklabels(['0', '0.1', '1', '10'])
    ax.set_ylim(0.45, 0.95); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel(r'Rate ratio $\nu/\lambda$')
    ax.set_ylabel('Admissible success rate')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FS_S, handlelength=1.9, columnspacing=0.7,
              borderaxespad=0.25)


def p_gamma(ax):
    """Admissible success versus a fixed intent precision for each number of required vehicles (volatile belief),
    with the leader rule at its mean transmitted precision."""
    Mm = J('expM'); ms = [3, 4, 7, 10]; g = np.array(GAMMAS)
    sty = [(RAMP[0], 'o', '-'), (RAMP[1], 's', (0, (4, 1.6))), (RAMP[2], 'D', '-.'), (RAMP[3], '^', (0, (1.2, 1.2)))]
    hs = []
    for m, (c, mk, ls) in zip(ms, sty):
        y = [Mm[key('M', False, m, gg)]['adm'][0] for gg in GAMMAS]
        e = [Mm[key('M', False, m, gg)]['adm'][1] for gg in GAMMAS]
        ax.errorbar(g, y, yerr=e, fmt='none', ecolor=c, elinewidth=0.6, capsize=1.1, zorder=2)
        hs += ax.plot(g, y, color=c, ls=ls, marker=mk, ms=2.6, mfc='white', mec=c, mew=0.7, lw=1.0, label=f'$m={m}$')
        cal = Mm[key('M', 'cal', m)]
        ax.plot(cal['gamma_mean'][0], cal['adm'][0], mk, ms=4.4, mfc=c, mec=c, zorder=5)
    hs.append(Line2D([], [], marker='o', ls='none', ms=4.0, mfc=INK, mec=INK, label='leader rule'))
    ax.set_xscale('symlog', linthresh=0.1, linscale=0.5); ax.minorticks_off()
    ax.set_xlim(-0.07, 20); ax.set_xticks([0, 0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(['0', '0.1', '0.3', '1', '3', '10'])
    ax.set_ylim(0.3, 1.02); ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(r'Intent precision $\gamma$'); ax.set_ylabel('Admissible success rate')
    ax.legend(handles=hs, loc='lower center', ncol=3, fontsize=FS_S, handlelength=1.2, columnspacing=0.25,
              borderaxespad=0.25, labelspacing=0.15, handletextpad=0.2, borderpad=0.3)


def p_outage_metric(ax, metric, ylabel):
    S = J('expC'); po = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for n in CTR4:
        y = [S[ck('C', n, 0.03, p)][metric][0] for p in po]; e = [S[ck('C', n, 0.03, p)][metric][1] for p in po]
        ctr_line(ax, po, y, n, e=e)
    ax.set_xlabel(r'Outage probability $p_{\mathrm{out}}$'); ax.set_ylabel(ylabel)
    ax.set_xlim(-0.02, 0.62); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


def fig_results():
    """Closed-loop results in four equal panels: (a) admissible success versus the number of teams with one shared
    link state, (b) commitment consensus versus the outage probability, (c) admissible success versus the forgetting rate
    (Theorem 2, Corollary 1) and (d) versus a fixed intent precision for four coordination demands (Theorem 1)."""
    fig, (a1, a2, a3, a4) = grid22(rows=2)
    p_force(a1, True); panel(a1, '(a)')
    p_outage_metric(a2, 'uoe', 'Commitment consensus'); a2.set_ylim(0.74, 0.97); a2.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95])
    panel(a2, '(b)')
    p_ridge(a3); panel(a3, '(c)')
    p_gamma(a4); panel(a4, '(d)')
    fig.legend(handles=ctr_handles(CTR4), loc='upper center', ncol=4, bbox_to_anchor=(block_center(), 1.0),
               fontsize=FS_S, columnspacing=1.4, handlelength=2.2)
    savefixed(fig, 'fig_results')


FIGURES = dict(scenario=fig_scenario, theory=fig_theory, results=fig_results, engineering=fig_engineering, links=fig_links)

if __name__ == '__main__':
    for n in (sys.argv[1:] or FIGURES):
        FIGURES[n]()
