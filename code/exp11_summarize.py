"""Summarise exp11 outputs (results/monotonicity/exp11) into summary.txt."""
import json, glob, os, collections, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'monotonicity', 'exp11')
out = []
for fam in ("freud", "octa", "octa3", "ujack", "baryocta"):
    R = [json.loads(l) for f in glob.glob(os.path.join(D, 'exhaust', f'{fam}_*.jsonl')) for l in open(f)]
    S = [r for r in R if 'summary' in r]
    R = [r for r in R if 'summary' not in r]
    ex = [r for r in R if r['cert'] and r['cert']['exact']]
    out.append(f"exhaustive {{-1,0,1}}^9 {fam}: matrices {sum(s['matrices'] for s in S)} (shards done {len(S)}), "
               f"float flags {len(R)}, exactly certified increases {len(ex)} "
               f"{dict(collections.Counter(tuple(r['step']) for r in ex))}")
for fam in ("ujack", "octa", "octa3", "baryocta", "baryfreud", "freud"):
    R = [json.loads(l) for f in glob.glob(os.path.join(D, 'search', f'{fam}_E*.jsonl')) for l in open(f)]
    R = [r for r in R if 'A' in r]
    ex = [r for r in R if r.get('cert') and r['cert']['exact']]
    if R:
        out.append(f"random integer search {fam}: matrices {len(R)}, exactly certified increases {len(ex)}")
for f in sorted(glob.glob(os.path.join(D, 'universal', '*.json'))) + [os.path.join(D, 'adapted_B.json')]:
    if os.path.exists(f):
        out.append(os.path.basename(f) + ': ' + json.dumps(json.load(open(f))))
for f in sorted(glob.glob(os.path.join(D, 'certs', '*.json'))):
    d = json.load(open(f))
    out.append(f"cert {os.path.basename(f)}: A={d['A']} {d['coarse']}->{d['fine']} a={d['a']} b={d['b']} "
               f"rho_float {d['rho_coarse_float']:.6f} -> {d['rho_fine_float']:.6f} primal {d['y'] is not None} dual {d['mu'] is not None}")
open(os.path.join(D, 'summary.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
