"""Further numbers quoted in the text: Bonferroni-corrected comparisons, holding rules conditioned on relocation
during an outage, the exact neighbor factor, the outage threshold of the measured links, the agreement between
co-simulation and decision layer, and the heartbeat-spaced realignment.

    python -m icaif.paper_numbers_extra
"""
import json
import numpy as np
from scipy.stats import norm
from .common import J, RAW, key, ck, pdiff, GAMMAS, cosim_rows

C4 = ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB']


def r3(x):
    return round(float(x), 3)


def zstat(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def zbonf(n):
    """Two-sided critical value of a Bonferroni correction over n comparisons at the 5% level."""
    return float(norm.ppf(1 - 0.025 / n))


def unified():
    S, R = J('expC'), RAW('expC')
    conds = [(0.0, False), (0.3, False), (0.6, False), (0.6, True)]
    zc = zbonf(len(conds) * 3)
    print('== main comparison, four units: IC-AIF minus X; Bonferroni over', len(conds) * 3, 'z >', r3(zc))
    for c in conds:
        out = {}
        for n in C4[1:]:
            a, b = R[ck('C', 'IC-AIF', 0.03, *c) + '|adm'], R[ck('C', n, 0.03, *c) + '|adm']
            m, h = pdiff(a, b); out[n] = (r3(m), r3(h), 'sig' if abs(zstat(a, b)) > zc else '')
        print(c, out)
    I, RI = J('expI'), RAW('expI')
    zf = zbonf(4 * 2 * 3)
    print('== force size at p_out=0.6: IC-AIF minus X; Bonferroni over 24, z >', r3(zf))
    for common in (False, True):
        for U in (2, 4, 6, 8):
            out = {}
            for n in C4[1:]:
                a, b = RI[key('I', 'IC-AIF', U, common) + '|adm'], RI[key('I', n, U, common) + '|adm']
                m, h = pdiff(a, b); out[n] = (r3(m), r3(h), r3(zstat(a, b)), 'sig' if abs(zstat(a, b)) > zf else '')
            print('shared' if common else 'indep', U, out)
    D = RAW('expDOM'); lams = [0.0, 0.02, 0.04, 0.06, 0.08]; pos = [0.0, 0.15, 0.3, 0.45, 0.6]
    zd = zbonf(25); ranks = []; n95 = nb = 0; vals = []
    for l in lams:
        for p in pos:
            means = {n: D[key('DOM', n, l, p) + '|adm'].mean() for n in C4}
            best = max(C4[1:], key=lambda n: means[n])
            a, b = D[key('DOM', 'IC-AIF', l, p) + '|adm'], D[key('DOM', best, l, p) + '|adm']
            z = zstat(a, b); n95 += abs(z) > 1.96; nb += abs(z) > zd; vals.append(pdiff(a, b)[0])
            ranks.append(sorted(C4, key=lambda n: -means[n]).index('IC-AIF') + 1)
    print('== 25-cell map: range', r3(min(vals)), r3(max(vals)), 'mean', r3(np.mean(vals)), '| unadjusted 95%:', n95,
          '| Bonferroni (z >', r3(zd), '):', nb, '| rank counts 1..4:', [ranks.count(r) for r in (1, 2, 3, 4)])
    print('== messages per episode at p_out=0.3', {n: r3(S[ck('C', n, 0.03, 0.3)]['msgs'][0]) for n in C4})
    print('== unity of effort at p_out=0.3', {n: r3(S[ck('C', n, 0.03, 0.3)]['uoe'][0]) for n in C4})
    I = J('expI')
    print('== unity of effort, shared link, six and eight units', {U: {n: r3(I[key('I', n, U, True)]['uoe'][0]) for n in C4} for U in (6, 8)})
    print('== HRL minus Directive, max |difference| over p_out in {0, 0.3, 0.6}',
          r3(max(abs(pdiff(R[ck('C', 'HRL', 0.03, p) + '|adm'], R[ck('C', 'Directive', 0.03, p) + '|adm'])[0]) for p in (0.0, 0.3, 0.6))))


def holding_conditional():
    H, RH = J('expH'), RAW('expH')
    names = ['Latest message', 'Latest + timeout', 'Volatile w/o N', 'Latest + timeout w/o N', 'Accumulating',
             'Fusion', 'C-POMDP-FB', 'Directive-FB']
    print('== holding rules: volatile minus rule, in episodes with and without relocation during an outage')
    for c in [(0.3, False), (0.6, False), (0.6, True)]:
        k0 = json.dumps(['H', 'Volatile (IC-AIF)', c[0], c[1]])
        sel = RH[k0 + '|reloc_out'] > 0
        print(c, 'share with relocation during an outage', r3(sel.mean()))
        for n in names:
            kn = json.dumps(['H', n, c[0], c[1]])
            assert np.array_equal(RH[kn + '|reloc_out'], RH[k0 + '|reloc_out'])
            a, b = RH[k0 + '|adm'], RH[kn + '|adm']
            print('   %-24s' % n, 'with', tuple(map(r3, pdiff(a[sel], b[sel]))), 'without', tuple(map(r3, pdiff(a[~sel], b[~sel]))),
                  'all', tuple(map(r3, pdiff(a, b))))
        a = RH[json.dumps(['H', 'Volatile w/o N', c[0], c[1]]) + '|adm']; b = RH[json.dumps(['H', 'Latest + timeout w/o N', c[0], c[1]]) + '|adm']
        print('   without neighbours, volatile minus timeout: with', tuple(map(r3, pdiff(a[sel], b[sel]))),
              'without', tuple(map(r3, pdiff(a[~sel], b[~sel]))))


def neighbour_factor():
    X = RAW('expNBX')
    print('== exact common-cause neighbour factor minus product, and IC-AIF minus X under each form')
    for tag, p, cm in [('4', 0.3, False), ('4', 0.6, False), ('4', 0.6, True), ('6', 0.6, True), ('8', 0.6, True)]:
        k = lambda n, f: json.dumps(['NBX', n, f, tag, p, cm]) + '|adm'
        ch = {n: tuple(map(r3, pdiff(X[k(n, 'common')], X[k(n, 'product')]))) for n in C4}
        lead = {f: {n: tuple(map(r3, pdiff(X[k('IC-AIF', f)], X[k(n, f)]))) for n in C4[1:]} for f in ('product', 'common')}
        print('U', tag, 'p_out', p, 'shared' if cm else 'indep', '| change', ch, '| IC-AIF lead', lead)


def link_threshold():
    from .linktrace import traces
    print('== measured links: outage probability per threshold and height')
    for thr in (-13.0, -15.0, -17.0):
        print(thr, {h: r3(1 - np.concatenate(traces(h, thr)).mean()) for h in (65, 85, 105, 125)})
    L, RL = J('expLTTHR'), RAW('expLTTHR')
    LT = J('expLT')
    for thr in (-13.0, -17.0):
        spread = []; lead = []
        for U in (4, 6):
            common = U == 6
            for h in (65, 85, 105, 125):
                v = {n: L[json.dumps(['LTTHR', n, U, h, thr])]['adm'][0] for n in C4}
                spread.append(max(v.values()) - min(v.values()))
                best = max(C4[1:], key=lambda n: v[n])
                a = RL[json.dumps(['LTTHR', 'IC-AIF', U, h, thr]) + '|adm']; b = RL[json.dumps(['LTTHR', best, U, h, thr]) + '|adm']
                lead.append((U, h, r3(pdiff(a, b)[0]), r3(pdiff(a, b)[1])))
        print('threshold', thr, 'largest spread between controllers', r3(max(spread)), '| IC-AIF minus best other', lead)
    sp = []
    for U in (4, 6):
        for h in (65, 85, 105, 125):
            v = {n: LT[json.dumps(['LT', n, U, h, U == 6])]['adm'][0] for n in C4}
            sp.append(max(v.values()) - min(v.values()))
    print('threshold -15 (submitted), same 8 cases: largest spread', r3(max(sp)))


def cosim():
    rows = cosim_rows('cosim')
    a = np.array([r['success'] > 0 for r in rows]); b = np.array([r['ref']['success'] > 0 for r in rows])
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    print('== co-simulation versus decision layer: runs', len(rows), 'agree', int((a == b).sum()),
          'co-sim only', int((a & ~b).sum()), 'decision layer only', int((~a & b).sum()), 'both fail', int((~a & ~b).sum()),
          'kappa', r3((po - pe) / (1 - pe)), 'expected agreement', r3(pe))
    dis = a != b
    msgs = np.array([r['msgs_down'] + r['msgs_up'] for r in rows], float)
    feats = (('late share of messages', np.array([r['late_down'] + r['late_up'] for r in rows], float) / np.maximum(1, msgs)),
             ('missed deadlines', np.array([r['missed'] for r in rows], float)),
             ('waypoint error p95', np.array([r['track_p95'] for r in rows], float)))
    for name, x in feats:
        hi = x > np.median(x)
        print('   discordance, %-24s above median %.3f (n=%d) | at or below %.3f (n=%d)' % (name, dis[hi].mean(), hi.sum(),
                                                                                         dis[~hi].mean(), (~hi).sum()))
    print('   expected agreement by chance (runs)', r3(pe * len(rows)))


def realign_heartbeat():
    T = J('theory')['realign']
    d = 0.0
    for k in ('0.0', '0.005', '0.02', '0.05'):
        d = max(d, float(np.max(np.abs(np.array(T['curves'][k]['mean']) - np.array(T['curves_hb'][k]['mean'])))))
    print('== realignment, consecutive versus heartbeat-spaced messages: largest difference', r3(d))
    print('   heartbeat volatile ranges', {k: (r3(min(T['curves_hb'][k]['mean'][1:])), r3(max(T['curves_hb'][k]['mean'][1:]))) for k in ('0.005', '0.02', '0.05')})


def precision():
    Mm = J('expM')
    print('== precision sweep (p_out=0.3): gamma=0, best gamma, commander rule and its mean precision')
    for m in (3, 4, 7, 10):
        y = np.array([Mm[key('M', False, m, g)]['adm'][0] for g in GAMMAS])
        print('m', m, 'g0', r3(y[0]), 'best', r3(y.max()), 'at', GAMMAS[int(np.argmax(y))], 'gain', r3(y.max() - y[0]),
              'rule', r3(Mm[key('M', 'cal', m)]['adm'][0]), 'gap', r3(y.max() - Mm[key('M', 'cal', m)]['adm'][0]),
              'mean gamma', r3(Mm[key('M', 'cal', m)]['gamma_mean'][0]))
    RD = RAW('expD')
    print('== epistemic value: with minus without', {p: tuple(map(r3, pdiff(RD[key('D', 'with epistemic value', p) + '|adm'],
                                                                           RD[key('D', 'Full IC-AIF', p) + '|adm']))) for p in (0.3, 0.6)})


if __name__ == '__main__':
    unified(); holding_conditional(); neighbour_factor(); link_threshold(); cosim(); realign_heartbeat(); precision()
