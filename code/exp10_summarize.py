import json, glob, sys, collections
tot = collections.Counter(); div = collections.Counter(); nond = collections.Counter(); best = {}
for f in sorted(glob.glob(sys.argv[1] + '/s_*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        key = (r['n'], r['m'], r['fam']); tot[key] += 1
        d = [v for v in r['viol'] if v[1] % v[0] == 0]; nd = [v for v in r['viol'] if v[1] % v[0] != 0]
        if d:
            div[key] += 1
            for K, K2, g in d:
                rel = g / r['vals'][str(K)]
                if key not in best or rel > best[key][0]: best[key] = (rel, K, K2, r['A'], r['den'], r['vals'])
        if nd: nond[key] += 1
for k in sorted(tot): print(k, 'instances', tot[k], 'nondiv-viol', nond[k], 'DIV-viol', div[k], best.get(k, '')) 
