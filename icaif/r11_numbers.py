"""Numbers added in the revision: forgetting optimum with paired intervals and matched evidence for larger fleets.

python -m icaif.r11_numbers   (the persistence of the leader intent comes from python -m icaif.persistence)
"""
import json
import numpy as np
from .common import J, RAW, key, pdiff
from .experiments import NU_GRID

LAM = 0.03
S, RS = J('expS'), RAW('expS')
print('== forgetting rate nu (units of lambda): best, nu=lambda minus best, rates whose paired 95% interval reaches the best')
for p in (0.3, 0.6):
    for g in ('cal', 0.5, 2.0, 4.0):
        a = {li: RS[key('S2', li, p, g) + '|adm'] for li in NU_GRID}
        best = max(NU_GRID, key=lambda li: a[li].mean())
        within = [li for li in NU_GRID if li == best or sum(pdiff(a[li], a[best])) >= 0]
        lam_li = min(NU_GRID, key=lambda li: abs(li - LAM))
        d = pdiff(a[lam_li], a[best])
        print(p, g, 'best', round(best / LAM, 2), 'nu=lambda minus best', tuple(round(x, 4) for x in d),
              'within', round(min(within), 3), '..', round(max(within), 3), '(factor', round(max(within) / min(within), 2), ')')
X = RAW('expNBX')
k = lambda n, f, tag: json.dumps(['NBX', n, f, tag, 0.6, True]) + '|adm'
print('== shared outage, p_out 0.6: IC-AIF (product) minus X (exact likelihood); IC-AIF product minus exact')
for tag in ('4', '6', '8'):
    a = X[k('IC-AIF', 'product', tag)]
    print(tag, {n: tuple(round(x, 4) for x in pdiff(a, X[k(n, 'common', tag)])) for n in ('Fusion', 'C-POMDP-FB', 'Directive-FB')},
          'IC-AIF', tuple(round(x, 4) for x in pdiff(a, X[k('IC-AIF', 'common', tag)])),
          'baseline gains', {n: tuple(round(x, 4) for x in pdiff(X[k(n, 'common', tag)], X[k(n, 'product', tag)]))
                             for n in ('Fusion', 'C-POMDP-FB', 'Directive-FB')})
