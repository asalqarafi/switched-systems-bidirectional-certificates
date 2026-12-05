"""exp12 (tema-03): all nested period-two diagonal rules on exactly the rays R_K (n = 3).

A nested cell rule with period two that is the same at every level chooses, on each facet, the constant
'+' diagonal, the constant '-' diagonal, or the checkerboard.
With independent choices on the six facets there are 3^6 = 729 rules; '++++++' is Freudenthal (Phi_K).
For every rule we look for a single matrix with an exactly certified increase at K = 1 -> 2 (or 2 -> 4),
scanning a library: known counterexamples and their conjugates by the 48 signed permutations, then the
19 683 matrices {-1,0,1}^{3x3}.
usage: exp12_period2.py OUT.json WORKERS LIBRARY.json
"""
import sys, json, itertools, time
from fractions import Fraction as Fr
import numpy as np
from multiprocessing import Pool
from exp11_fans import GFan, refines, freud
from exp12_certify import solve_exact, cw

def rule_fan(K, pat):
    rays, cones, idx = [], [], {}
    def rid(p):
        if p not in idx:
            idx[p] = len(rays); rays.append(p)
        return idx[p]
    for p in itertools.product(range(-K, K + 1), repeat=3):
        if max(map(abs, p)) == K:
            rid(p)
    f = 0
    for j in range(3):
        for sg in (1, -1):
            fr = [k for k in range(3) if k != j]
            def pt(u, v):
                q = [0, 0, 0]; q[j] = sg * K; q[fr[0]] = u; q[fr[1]] = v
                return rid(tuple(q))
            for b0, b1 in itertools.product(range(-K, K), repeat=2):
                c00, c10, c01, c11 = pt(b0, b1), pt(b0 + 1, b1), pt(b0, b1 + 1), pt(b0 + 1, b1 + 1)
                plus = pat[f] == '+' or (pat[f] == 'c' and (b0 + b1) % 2 == 0)
                if plus:
                    cones += [(c00, c10, c11), (c00, c01, c11)]
                else:
                    cones += [(c00, c10, c01), (c10, c11, c01)]
            f += 1
    return GFan(rays, cones, pat)

def rho(M):
    return float(max(abs(np.linalg.eigvals(M))))

def signed_perms():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3), int)
            for i in range(3):
                S[i, p[i]] = s[i]
            out.append(S)
    return out

LIB = None
def init(lib):
    global LIB
    LIB = lib

def exact_rows(F, A):
    return {k: row for k, row in enumerate(F.lift(A, exact=True)) if row}

def certify(F1, F2, A, r1, r2):
    gap = r2 - r1
    a = Fr(r1 + gap / 3).limit_denominator(10**4)
    b = Fr(r2 - gap / 3).limit_denominator(10**4)
    if not a < b:
        return None
    y = solve_exact(exact_rows(F1, A), len(F1.rays), a)
    mu = cw(exact_rows(F2, A), len(F2.rays), b)
    if y is None or min(y) <= 0 or mu is None:
        return None
    return {"a": str(a), "b": str(b)}

def test_rule(pat):
    F1, F2 = rule_fan(1, pat), rule_fan(2, pat)
    nested = refines(F2, F1)[0] and F1.check_complete()[0] and F2.check_complete()[0]
    for A in LIB:
        r1 = rho(F1.lift(A))
        r2 = rho(F2.lift(A))
        if r2 > r1 * (1 + 1e-4) + 1e-9:
            c = certify(F1, F2, A, r1, r2)
            if c:
                return {"rule": pat, "nested": nested, "step": "1->2", "A": A, "rho1": r1, "rho2": r2, **c}
    return {"rule": pat, "nested": nested, "step": None}

def main(out, workers, libfile):
    base = json.load(open(libfile))
    lib, seen = [], set()
    for A in base:
        for S in signed_perms():
            C = (S.T @ np.array(A) @ S).tolist()
            key = tuple(map(tuple, C))
            if key not in seen:
                seen.add(key); lib.append(C)
    tern = [np.array(p).reshape(3, 3).tolist() for p in itertools.product((-1, 0, 1), repeat=9)]
    lib += [A for A in tern if tuple(map(tuple, A)) not in seen]
    print("library:", len(lib), flush=True)
    rules = [''.join(p) for p in itertools.product('+-c', repeat=6)]
    t0 = time.time()
    res = []
    with Pool(workers, initializer=init, initargs=(lib,)) as P:
        for r in P.imap_unordered(test_rule, rules):
            res.append(r)
            if len(res) % 50 == 0:
                print(len(res), "rules,", sum(1 for x in res if x["step"]), "with certified increase", f"{time.time()-t0:.0f}s", flush=True)
    bad = [r for r in res if not r["step"]]
    print("rules without a certified increase at 1->2:", len(bad), [r["rule"] for r in bad][:50], flush=True)
    print("all nested:", all(r["nested"] for r in res), flush=True)
    json.dump(res, open(out, "w"))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
