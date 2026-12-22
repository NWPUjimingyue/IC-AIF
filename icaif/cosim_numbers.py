"""Numbers of the distributed co-simulation quoted in the text."""
import os
import numpy as np
from .common import cosim_rows, wilson, RES

rows = cosim_rows('cosim')
print('runs', len(rows))
C = ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB']
inside = 0; overlap = 0; cells = 0
for cond in ('blackout', 'nominal', 'severe'):
    for c in C:
        rr = [r for r in rows if r['controller'] == c and r['cond'] == cond]
        n = len(rr)
        k = sum(r['success'] > 0 and r['roe'] == 0 for r in rr)
        kr = sum(r['ref']['success'] > 0 and r['ref']['roe'] == 0 for r in rr)
        lo, hi = wilson(k, n); lo2, hi2 = wilson(kr, n)
        cells += 1; inside += lo <= kr / n <= hi; overlap += not (hi < lo2 or hi2 < lo)
        print(cond, c, n, k, kr, round(k / n, 3), round(kr / n, 3))
print('ref inside co-sim interval', inside, 'of', cells, 'overlap', overlap)
a = np.array([r['success'] > 0 for r in rows]); b = np.array([r['ref']['success'] > 0 for r in rows])
print('agree', int((a == b).sum()), 'co-sim only', int((a & ~b).sum()), 'ref only', int((~a & b).sum()))
from scipy.stats import binom
n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
print('exact McNemar p', min(1.0, 2 * binom.cdf(min(n01, n10), n01 + n10, 0.5)))
W_ = []
for cond in ('blackout', 'nominal', 'severe'):
    for c in C:
        rr = [r for r in rows if r['controller'] == c and r['cond'] == cond]
        lo, hi = wilson(sum(r['success'] > 0 and r['roe'] == 0 for r in rr), len(rr)); W_.append(hi - lo)
print('Wilson interval widths', round(min(W_), 3), 'to', round(max(W_), 3))
for c in C:
    rr = [r for r in rows if r['controller'] == c]
    print('pooled', c, sum(r['success'] > 0 and r['roe'] == 0 for r in rr), len(rr),
          'ref', sum(r['ref']['success'] > 0 and r['ref']['roe'] == 0 for r in rr))
print('datagrams mean', np.mean([r['datagrams'] for r in rows]), 'resends', sum(r['resends'] for r in rows))
print('lat mean ms', np.mean([r['lat_ms_mean'] for r in rows]), 'p95', np.mean([r['lat_ms_p95'] for r in rows]))
print('late down per run', np.mean([r['late_down'] for r in rows]), 'late up', np.mean([r['late_up'] for r in rows]),
      'missed', np.mean([r['missed'] for r in rows]))
print('frac late down', sum(r['late_down'] for r in rows) / max(1, sum(r['msgs_down'] for r in rows)),
      'frac late up', sum(r['late_up'] for r in rows) / max(1, sum(r['msgs_up'] for r in rows)))
print('min sep', min(r['min_sep'] for r in rows), 'incursion runs', sum(r['incursion'] > 0 for r in rows),
      'roe-violation runs', sum(r['roe'] > 0 for r in rows), 'ref roe runs', sum(r['ref']['roe'] > 0 for r in rows))
te = []
for r in rows:
    d = np.load(os.path.join(RES, 'cosim', f"{r['cond']}_{r['controller']}_{r['seed']}.npz"))
    x = d['track_err']; te.append(x[np.isfinite(x)])
te = np.concatenate(te)
print('waypoint err median', np.median(te), 'frac > 3 m', np.mean(te > 3.0))
print('wall s', np.percentile([r['wall'] for r in rows], [5, 50, 95]), 'sim s', np.percentile([r['sim_time'] for r in rows], [5, 50, 95]),
      'speed-up median', np.median([r['sim_time'] / r['wall'] for r in rows]))
