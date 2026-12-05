import sys, json, glob, collections
from fractions import Fraction
recs = []
for f in sorted(glob.glob(sys.argv[1] + "/exp04_shard*.jsonl")):
    recs += [json.loads(l) for l in open(f)]
print("records", len(recs), "pairs", len({(r['i'], r['j']) for r in recs}))
print("conflicts", sum('CONFLICT' in r for r in recs))
tab = collections.Counter()
for r in recs:
    a = float(Fraction(r['alpha']))
    lo, hi = a * r['lb'], a * r['ub']
    if hi < 1 - 1e-9:
        truth = 'JSR<1'
    elif lo > 1 + 1e-9:
        truth = 'JSR>1'
    elif abs(lo - 1) < 1e-9 and abs(hi - 1) < 1e-9:
        truth = 'JSR=1'
    else:
        truth = 'bracket∋1'
    r['truth'] = truth
    tab[(truth, r['out'])] += 1
for k in sorted(tab):
    print(k, tab[k])
# K needed for STABLE
kc = collections.Counter(r['K'] for r in recs if r['out'] == 'STABLE')
print("STABLE by K", sorted(kc.items()))
wl = collections.Counter(len(r['word']) for r in recs if r['out'] == 'UNSTABLE')
print("UNSTABLE by word length", sorted(wl.items()))
# template-only nonexistence before stability: stable systems with a NONEXIST at a coarser level
ne = [r for r in recs if r['out'] == 'STABLE' and any(o == 'NONEXIST' for K, o in r['levels'])]
print("stable systems with an exact NONEXIST dual at a coarser fan:", len(ne))
for r in ne[:5]:
    print("  ", r['A'], r['B'], r['alpha'], r['levels'], 'lb=%.5f ub=%.5f' % (r['lb'], r['ub']))
und = collections.Counter(o for r in recs for K, o in r['levels'] if o == 'UNDECIDED_LEVEL')
print("levels where neither primal nor exact dual could be produced:", und)
print("max sec", max(r['sec'] for r in recs))
