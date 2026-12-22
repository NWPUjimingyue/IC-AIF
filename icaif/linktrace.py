"""Measured link states of cellular-connected UAV flights.

Source: public UAV cellular dataset of a 4G LTE network in a suburban environment (20 flights over three routes at
65, 85, 105 and 125 m, one log entry per second), https://github.com/Mehranbjt/UAVCellularDataset_Suburban
(Behjati et al., Sensors 22(15):5522, 2022).

A decision step lasts 2.5 s, as in the co-simulation.  The link of a step is down when the RSRQ of the serving cell
at the start of the step lies below -15 dB.  Only the airborne part of a flight (height at least 80 % of the nominal
height) is used, and gaps of at most 5 s in the log are bridged by the last value.  Flights whose median logging
interval exceeds 1 s are excluded.

    python -m icaif.linktrace /path/to/UAVCellularDataset_Suburban.xlsx
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('ICAIF_RES', os.path.join(os.path.dirname(HERE), 'results'))
STEP_S = 2.5
RSRQ_MIN = -15.0


def flight_series(v, nominal):
    v = v.copy()
    v['ts'] = pd.to_datetime(v['Timestamp'].astype(str), format='%Y.%m.%d_%H.%M.%S', errors='coerce')
    for c in ('RSRQ', 'Height', 'Latitude', 'Longitude'):
        v[c] = pd.to_numeric(v[c], errors='coerce')
    v = v.dropna(subset=['ts'])
    dt_med = v['ts'].diff().dt.total_seconds().median()
    g = v.groupby('ts').agg(RSRQ=('RSRQ', 'min'), H=('Height', 'max'), lat=('Latitude', 'first'),
                            lon=('Longitude', 'first')).sort_index()
    g = g[g.H >= 0.8 * nominal]
    sec = pd.date_range(g.index[0], g.index[-1], freq='1s')
    return g.reindex(sec).ffill(limit=5), dt_med


def build(xlsx):
    sheets = pd.read_excel(xlsx, sheet_name=None)
    out, meta = {}, []
    for name, v in sheets.items():
        route, h, rep = name.split('-')
        s, dt_med = flight_series(v, int(h))
        if dt_med > 1.0:
            continue
        idx = np.arange(0, len(s), STEP_S).astype(int)
        rsrq = s['RSRQ'].values[idx]
        up = ~(rsrq < RSRQ_MIN)
        out['up|' + name] = up
        out['rsrq|' + name] = s['RSRQ'].values
        out['lat|' + name] = s['lat'].values
        out['lon|' + name] = s['lon'].values
        meta.append((name, route, int(h), int(rep), len(up), float(1 - up.mean())))
    out['meta'] = np.array([f'{n}|{r}|{h}|{p}|{L}|{q:.4f}' for n, r, h, p, L, q in meta])
    np.savez_compressed(os.path.join(RES, 'linktrace.npz'), **out)
    for m in meta:
        print('  %-9s route %-2s %3d m  %3d steps  outage %.3f' % (m[0], m[1], m[2], m[4], m[5]))
    return out


_CACHE = {}


def traces(height, thr=RSRQ_MIN):
    """Boolean link-up sequences (one per decision step) of all flights at the given height; a step is down when
    the RSRQ at its start lies below thr (dB)."""
    if (height, thr) not in _CACHE:
        d = np.load(os.path.join(RES, 'linktrace.npz'))
        names = [m.split('|')[0] for m in d['meta'] if int(m.split('|')[2]) == int(height)]
        if thr == RSRQ_MIN:
            _CACHE[(height, thr)] = [d['up|' + n].astype(bool) for n in names]
        else:
            out = []
            for n in names:
                r = d['rsrq|' + n]
                idx = np.arange(0, len(r), STEP_S).astype(int)
                out.append(~(r[idx] < thr))
            _CACHE[(height, thr)] = out
    return _CACHE[(height, thr)]


def windows(height, B, U, T, common, seed, thr=RSRQ_MIN):
    """Link states (B, U, T): every unit replays a window of T steps of a measured flight at this height; with
    common=True all units of an episode share one window."""
    tr = traces(height, thr)
    rng = np.random.default_rng(seed + 104729)
    out = np.ones((B, U, T), bool)
    for b in range(B):
        for u in range(U):
            if common and u > 0:
                out[b, u] = out[b, 0]
                continue
            f = tr[rng.integers(len(tr))]
            o = rng.integers(0, len(f) - T + 1)
            out[b, u] = f[o:o + T]
    return out


if __name__ == '__main__':
    build(sys.argv[1])
