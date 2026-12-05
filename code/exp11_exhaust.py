"""exp11: exhaustive single-matrix scan over A in {-1,0,1}^{3x3} (shard SHARD of NSH)
for a fixed nested family of fans; records every float increase of rho(lift) along the
chain (relative > 1e-8) and certifies it exactly (exp11_search.certify).

usage: exp11_exhaust.py FAMILY SHARD NSH OUT.jsonl
"""
import sys, json, time, itertools
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from exp11_search import chain, certify, rho

if __name__ == '__main__':
    fam, sh, nsh, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    fans = chain(fam)
    t0 = time.time()
    n_done = n_inc = n_cert = 0
    with open(outp, 'w') as fo:
        for idx, ent in enumerate(itertools.product((-1, 0, 1), repeat=9)):
            if idx % nsh != sh:
                continue
            A = [list(ent[0:3]), list(ent[3:6]), list(ent[6:9])]
            vals = [rho(F.lift(A)) for F in fans]
            n_done += 1
            for j in range(len(fans) - 1):
                if vals[j + 1] > vals[j] * (1 + 1e-8) + 1e-10:
                    n_inc += 1
                    c = certify(fans[j], fans[j + 1], A, vals[j], vals[j + 1])
                    n_cert += bool(c and c['exact'])
                    fo.write(json.dumps({'A': A, 'step': [fans[j].name, fans[j + 1].name], 'vals': vals, 'cert': c}) + '\n')
                    fo.flush()
        fo.write(json.dumps({'summary': True, 'family': fam, 'shard': sh, 'nsh': nsh, 'matrices': n_done,
                             'float_increases': n_inc, 'exact_certified': n_cert, 'sec': time.time() - t0}) + '\n')
    print('done', fam, sh, n_done, n_inc, n_cert, time.time() - t0)
