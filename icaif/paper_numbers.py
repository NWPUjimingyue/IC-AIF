"""Numbers quoted in the text (paired differences with 95% half-widths)."""
import json
import numpy as np
from .common import J, RAW, key, ck, pdiff, GAMMAS

MAIN = ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB', 'HRL', 'Indep-AIF', 'Directive', 'C-POMDP']
C4 = ['IC-AIF', 'Fusion', 'C-POMDP-FB', 'Directive-FB']


def r3(x):
    return round(float(x), 3)


def main():
    S, R = J('expC'), RAW('expC')
    print('== main comparison (adm, half-width)')
    for c in [(0.0, False), (0.3, False), (0.6, False), (0.3, True), (0.6, True)]:
        print(c, {n: (r3(S[ck('C', n, 0.03, *c)]['adm'][0]), r3(S[ck('C', n, 0.03, *c)]['adm'][1])) for n in MAIN})
    print('== IC-AIF minus controller')
    for c in [(0.0, False), (0.3, False), (0.6, False), (0.3, True), (0.6, True)]:
        print(c, {n: tuple(map(r3, pdiff(R[ck('C', 'IC-AIF', 0.03, *c) + '|adm'], R[ck('C', n, 0.03, *c) + '|adm'])))
                  for n in MAIN[1:]})
    print('== lambda sweep at 0.3: IC-AIF minus')
    for lam in (0.0, 0.02, 0.04, 0.06, 0.08):
        print(lam, {n: tuple(map(r3, pdiff(R[ck('C', 'IC-AIF', lam, 0.3) + '|adm'], R[ck('C', n, lam, 0.3) + '|adm'])))
                    for n in C4[1:]}, {n: r3(S[ck('C', n, lam, 0.3)]['adm'][0]) for n in C4})
    print('== gain from neighbours (with minus without)')
    for c in [(0.3, False), (0.6, False), (0.3, True), (0.6, True)]:
        print(c, {n: tuple(map(r3, pdiff(R[ck('C', n, 0.03, *c) + '|adm'], R[ck('C', n + ' (no N)', 0.03, *c) + '|adm'])))
                  for n in C4})
    print('== without neighbours: IC-AIF (no N) minus X (no N)')
    for c in [(0.3, False), (0.6, False), (0.6, True)]:
        print(c, {n: tuple(map(r3, pdiff(R[ck('C', 'IC-AIF (no N)', 0.03, *c) + '|adm'], R[ck('C', n + ' (no N)', 0.03, *c) + '|adm'])))
                  for n in C4[1:]}, {n: r3(S[ck('C', n + ' (no N)', 0.03, *c)]['adm'][0]) for n in C4})
    print('== fallback effect (FB minus no FB) at 0.6')
    print(tuple(map(r3, pdiff(R[ck('C', 'Directive-FB', 0.03, 0.6) + '|adm'], R[ck('C', 'Directive', 0.03, 0.6) + '|adm']))),
          tuple(map(r3, pdiff(R[ck('C', 'C-POMDP-FB', 0.03, 0.6) + '|adm'], R[ck('C', 'C-POMDP', 0.03, 0.6) + '|adm']))))
    print('== HRL minus Directive', {p: tuple(map(r3, pdiff(R[ck('C', 'HRL', 0.03, p) + '|adm'], R[ck('C', 'Directive', 0.03, p) + '|adm'])))
                                     for p in (0.0, 0.3, 0.6)})
    print('== time to success, unity of effort, messages at 0.3')
    for n in C4 + ['Directive']:
        v = S[ck('C', n, 0.03, 0.3)]
        print(n, r3(v['t_succ'][0]), r3(v['uoe'][0]), r3(v['msgs'][0]))
    print('== failure causes at 0.6 (attrition, commanded wrong, other wrong, objective late)')
    for n in MAIN:
        c = R[ck('C', n, 0.03, 0.6) + '|cause'].astype(int)
        print(n, [r3(np.mean(c == k)) for k in (1, 2, 3, 4)])
    D = RAW('expDOM')
    print('== dominance map (IC-AIF minus best other), family-wise')
    lams = [0.0, 0.02, 0.04, 0.06, 0.08]; pos = [0.0, 0.15, 0.3, 0.45, 0.6]; nsig = 0; ninc = 0; vals = []
    for l in lams:
        row = []
        for p in pos:
            best = max(C4[1:], key=lambda n: D[key('DOM', n, l, p) + '|adm'].mean())
            m, h = pdiff(D[key('DOM', 'IC-AIF', l, p) + '|adm'], D[key('DOM', best, l, p) + '|adm'])
            hf = h * 3.29 / 1.96; vals.append(m)
            nsig += abs(m) > hf; ninc += abs(m) <= h
            row.append((r3(m), best[:2], '*' if abs(m) > hf else ''))
        print(l, row)
    print('cells with family-wise significance', nsig, 'cells with 95% interval including zero', ninc,
          'range', r3(min(vals)), r3(max(vals)))
    M = J('expMSG')
    print('== uplink')
    for n in C4:
        print(n, {p: [(v, r3(M[key('MSG', n, v, p)]['adm'][0]), r3(M[key('MSG', n, v, p)]['msgs'][0]))
                      for v in ('per-step', 'ET-0.5', 'ET-1.0')] for p in (0.3, 0.6)})
    H, RH = J('expH'), RAW('expH')
    print('== holding rules')
    from .experiments import holding_rules
    names = [n for n, _ in holding_rules()] + C4[1:]
    for c in [(0.0, False), (0.3, False), (0.6, False), (0.6, True)]:
        k0 = json.dumps(['H', 'Volatile (IC-AIF)', c[0], c[1]])
        print(c, {n: (r3(H[json.dumps(['H', n, c[0], c[1]])]['adm'][0]),
                      tuple(map(r3, pdiff(RH[k0 + '|adm'], RH[json.dumps(['H', n, c[0], c[1]]) + '|adm']))))
                  for n in names})
    print('realign at 0.3', {n: r3(H[json.dumps(['H', n, 0.3, False])]['realign'][0]) for n in names})
    RD = RAW('expD')
    print('== ablations (variant minus full)')
    for n in ['fixed precision 0.5', 'w/o N', 'per-step N', 'with epistemic value', 'w/o reports', 'event-triggered reports',
              'w/o constraints']:
        print(n, {p: tuple(map(r3, pdiff(RD[key('D', n, p) + '|adm'], RD[key('D', 'Full IC-AIF', p) + '|adm']))) for p in (0.3, 0.6)},
              {p: r3(J('expD')[key('D', n, p)]['msgs'][0]) for p in (0.3, 0.6)})
    S2 = J('expS')
    from .experiments import NU_GRID
    print('== nu sweep')
    for g in (0.5, 2.0, 4.0, 'cal'):
        for p in (0.3, 0.6):
            print(g, p, [(round(li / 0.03, 2), r3(S2[key('S2', li, p, g)]['adm'][0])) for li in NU_GRID])
    RG = J('expRANGE')
    print('== observation range')
    for n in C4:
        print(n, {cm: [r3(RG[json.dumps(['RANGE', n, r_, cm])]['adm'][0]) for r_ in (0, 2, 3, 4, 6, 8)] for cm in (False, True)})
    Rr, RR = J('expR'), RAW('expR')
    print('== mismatch: IC-AIF minus best other; values')
    for cn in ['matched', 'lam 0 (model 0.03)', 'lam 0.08 (model 0.03)', 'local kernel', 'bursty kernel', 'sensor model']:
        for p in (0.3, 0.6):
            best = max(C4[1:], key=lambda n: RR[key('R', n, cn, p) + '|adm'].mean())
            print(cn, p, best, tuple(map(r3, pdiff(RR[key('R', 'IC-AIF', cn, p) + '|adm'], RR[key('R', best, cn, p) + '|adm']))),
                  {n: r3(Rr[key('R', n, cn, p)]['adm'][0]) for n in C4})
    I = J('expI'); RI = RAW('expI')
    print('== force size at 0.6')
    for common in (False, True):
        for U in (2, 4, 6, 8):
            best = max(C4[1:], key=lambda n: I[key('I', n, U, common)]['adm'][0])
            print(common, U, {n: r3(I[key('I', n, U, common)]['adm'][0]) for n in C4 + ['Indep-AIF']}, 'best other', best)
    G = J('expG')['summary']
    print('== blackout')
    for n, v in G.items():
        print(n, r3(v['adm']), r3(v['succ_by_blackout_end']), r3(v['t_succ']))
    sr = J('expG')['series']
    for n in ('IC-AIF', 'IC-AIF w/o N', 'IC-AIF, per-step N', 'IC-AIF (accumulating belief)'):
        q = sr[n]['q_old']
        print('q_old', n, 't14', r3(q[13]), 't26', r3(q[25]), 't34', r3(q[33]))
    print('nb_lo max', r3(max(sr['IC-AIF']['nb_lo_max'])), 'mean max', r3(max(sr['IC-AIF']['nb_lo'])))
    E = J('expE')
    print('== constraint precision')
    for kap in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 1e4]:
        v = E[key('E', kap)]
        print(kap, r3(v['roe_viol'][0]), r3(v['threat_steps'][0]), r3(v['losses'][0]), r3(v['adm'][0]), r3(v['t_succ'][0]))
    A = J('expA'); Mm = J('expM'); S1 = J('expS')
    print('== precision')
    for static in (True, False):
        y = [A[key('A', static, 0.04, g)]['adm'][0] for g in GAMMAS]
        print('lam0.04', static, 'best', r3(max(y)), 'at', GAMMAS[int(np.argmax(y))], 'g16', r3(y[-1]), 'range 0.3-16', r3(min(y[4:])), r3(max(y[4:])))
    for lam in [0.0, 0.01, 0.02, 0.04, 0.06, 0.08]:
        y = np.array([A[key('A', False, lam, g)]['adm'][0] for g in GAMMAS])
        cal = A[key('A', 'cal', lam)]
        print('volatile lam', lam, 'spread 0.3-16', r3(y[4:].max() - y[4:].min()), 'best', r3(y.max()), 'cal', r3(cal['adm'][0]), 'gcal', r3(cal['gamma_mean'][0]))
    for m in (3, 4, 7, 10):
        y = np.array([Mm[key('M', False, m, g)]['adm'][0] for g in GAMMAS])
        print('m', m, 'g0', r3(y[0]), 'best', r3(y.max()), 'at', GAMMAS[int(np.argmax(y))], 'cal', r3(Mm[key('M', 'cal', m)]['adm'][0]), 'gcal', r3(Mm[key('M', 'cal', m)]['gamma_mean'][0]))
    for ptp in (0.6, 0.7, 0.8, 0.9):
        y = np.array([S1[key('S1', ptp, g)]['adm'][0] for g in GAMMAS])
        print('ptp', ptp, 'g0', r3(y[0]), 'best', r3(y.max()), 'value', r3(y.max() - y[0]))
    T = J('timing'); print('== timing', {k: round(v['per_step_single_ms'], 3) for k, v in T.items()})


if __name__ == '__main__':
    main()
