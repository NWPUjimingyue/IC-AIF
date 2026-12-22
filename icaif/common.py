"""Result loaders, paired statistics and the plotting style shared by all figures (icaif.figures)."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('ICAIF_RES', os.path.join(HERE, 'results'))
OUT = os.environ.get('ICAIF_FIGDIR', os.path.join(HERE, 'figures'))
os.makedirs(OUT, exist_ok=True)

FS_B, FS_S = 8.5, 7.5                # base size (labels) and small size (ticks, legends, annotations), in pt
mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': FS_B, 'axes.labelsize': FS_B, 'axes.titlesize': FS_B,
    'legend.fontsize': FS_S, 'xtick.labelsize': FS_S, 'ytick.labelsize': FS_S,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45, 'xtick.minor.size': 1.4, 'ytick.minor.size': 1.4,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
    'xtick.top': True, 'ytick.right': True, 'axes.spines.top': True, 'axes.spines.right': True,
    'lines.linewidth': 1.0, 'lines.markersize': 3.4,
    'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.borderaxespad': 0.35, 'legend.labelspacing': 0.25,
    'legend.handletextpad': 0.5, 'legend.columnspacing': 1.0,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.015, 'pdf.fonttype': 42, 'axes.grid': False,
    'axes.axisbelow': True, 'axes.titlepad': 3.0, 'axes.labelpad': 2.0, 'hatch.linewidth': 0.5,
    'errorbar.capsize': 1.6})

TW = 5.40                            # text width of the single-column Elsevier layout (preprint, 12 pt), in inches


def J(name):
    with open(os.path.join(RES, name + '.json')) as f:
        return json.load(f)


def RAW(name):
    return np.load(os.path.join(RES, name + '_raw.npz'))


def key(*a):
    return json.dumps(list(a))


CHECK = None                         # optional layout check called as CHECK(fig, name, width_in) after saving


def pdiff(a, b):
    """Paired difference of per-episode outcomes: mean and 95% half-width."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# =================================================================================== main comparison
def ck(stage, name, lam, po, common=False):
    env = {'lam': lam, 'p_out': po}
    if common:
        env['link_common'] = True
    return json.dumps([stage, name] + [[k, env[k]] for k in sorted(env)])


# =================================================================================== analytical results
def phi_a(phi, nu, a, K=6):
    r = 1 - K * nu / (K - 1)
    s = 1 / K + (1 - 1 / K) * r ** np.asarray(a, float)
    return s * phi + (1 - s) * (1 - phi) / (K - 1)


# =================================================================================== precision (explanatory)
GAMMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 16.0]


# =================================================================================== scenario and blackout case


def representative_episode():
    tr = {n: np.load(os.path.join(RES, f'expG_traj_{n}.npz')) for n in ('IC-AIF', 'Directive-FB', 'Directive')}
    score = np.zeros(len(tr['IC-AIF']['t_succ']))
    # the stale intent at the start of the blackout must be the scripted one (S3)
    score += np.where(tr['IC-AIF']['iota'][13] == 2, 0, 999)
    for n, d in tr.items():
        ts = d['t_succ'].astype(float); med = np.median(ts[ts > 0])
        score += np.where(ts > 0, np.abs(ts - med), 99)
    return int(np.argmin(score)), tr


# =================================================================================== distributed co-simulation


def cosim_rows(sub='cosim'):
    rows = []
    import glob
    for f in sorted(glob.glob(os.path.join(RES, sub, 'campaign_w*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            if not r.get('error'):
                rows.append(r)
    return rows
