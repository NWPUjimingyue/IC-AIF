"""Nominal maritime scenario and the hyper-parameters selected on validation seeds (icaif/tuning.py)."""
import os, json
from .sim import Config

GEO = dict(G=30, K=6, T=60,
           sites=((3, 25), (11, 27), (20, 27), (27, 23), (26, 13), (15, 20)),
           unit_starts=((3, 1), (11, 1), (19, 1), (27, 1)),
           obstacles=((8, 10, 7, 9), (17, 19, 6, 8), (13, 15, 23, 24), (21, 23, 18, 19)),
           roe=((6, 23, 15, 16),),
           threat_centers=((4, 12), (12, 11), (20, 11), (26, 18)))
NOMINAL = dict(prior_acc=0.5, p_tp=0.7, p_fp=0.25, p_isr=0.2, rho_isr=0.5,
               p_out=0.3, out_len=15.0, lam=0.03)
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
# values used before tuning.py has been run (first-round selection)
_DEFAULT = {'IC-AIF': dict(gamma_mode='calibrated', premium=2.0, zeta=0.0, lam_int_extra=0.01, eta=1.0, h_report=0.5,
                           beta_tom=1.0, c_follow=0.8, R_obs=4, alpha=0.08, n_v=3, h_cmd=0.1),
            'Directive': dict(et_report=True, h_cmd=0.15, h_report=0.5),
            'Directive (per-step reports)': dict(h_cmd=0.15, dc_report_period=1),
            'Directive-FB': dict(et_report=True, fb_steps=3, h_cmd=0.15, alpha=0.08, h_report=0.5),
            'Fusion': dict(fuse_w=0.75, h_cmd=0.1, alpha=0.08, h_report=0.5, eta=1.0, zeta=0.0),
            'C-POMDP': dict(cpomdp_dist=0.01, cpomdp_hyst=0.05),
            'C-POMDP-FB': dict(cp_fb=True, fb_steps=2, alpha=0.08, cpomdp_dist=0.01, cpomdp_hyst=0.05),
            'C-POMDP-ET': dict(et_report=True, cpomdp_dist=0.01, cpomdp_hyst=0.05, h_report=0.5)}


def tuned(name):
    """Selected hyper-parameters of a controller (results/tuned.json when available)."""
    path = os.path.join(RES, 'tuned.json')
    if os.path.exists(path):
        d = json.load(open(path))
        if name in d:
            return dict(d[name])
    return dict(_DEFAULT[name])


def make(**kw):
    d = dict(GEO); d.update(NOMINAL); d.update(kw)
    return Config(**d)
