import json, glob, sys, collections
from fractions import Fraction
base = sys.argv[1]
Q = {(r['i'], r['j']): r['rq'] for f in glob.glob(base + '/exp08/*.jsonl') for l in open(f) for r in [json.loads(l)]}
R = [json.loads(l) for f in glob.glob(base + '/exp04/*.jsonl') for l in open(f)]
print("pairs with rq", len(Q), "missing", sum(v is None for v in Q.values()))
ratios = [Q[(r['i'], r['j'])] / r['ub'] for r in R if r['alpha'] == '1' and r['lb'] > 0.1 and Q[(r['i'], r['j'])]]
print("rho_quad/JSR(ub): max %.6f, share > 1+1e-4: %d of %d" % (max(ratios), sum(x > 1 + 1e-4 for x in ratios), len(ratios)))
c = collections.Counter()
for r in R:
    a = float(Fraction(r['alpha'])); q = Q[(r['i'], r['j'])]
    if r['out'] == 'STABLE':
        c['stable'] += 1
        if q is not None and a * q >= 1 + 1e-6: c['stable_noCQLF'] += 1
print(dict(c))
