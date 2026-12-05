"""exp12 (tema-03): full rational certificates (y on level 1, mu on level 2) for the 729 period-two rules,
from the witnesses found by exp12_period2.py.  usage: exp12_period2_certs.py period2.json OUT.json"""
import sys, json
from fractions import Fraction as Fr
from multiprocessing import Pool
from exp12_period2 import rule_fan, exact_rows
from exp12_certify import solve_exact, cw
from certs import verify_primal, verify_dual

def one(r):
    F1, F2 = rule_fan(1, r["rule"]), rule_fan(2, r["rule"])
    a, b = Fr(r["a"]), Fr(r["b"])
    y = solve_exact(exact_rows(F1, r["A"]), len(F1.rays), a)
    mu = cw(exact_rows(F2, r["A"]), len(F2.rays), b)
    okp = verify_primal([F1.lift(r["A"], exact=True)], y, a)[0]
    okd = verify_dual([F2.lift(r["A"], exact=True)], [mu], b)[0]
    return {"rule": r["rule"], "A": r["A"], "a": str(a), "b": str(b), "y": [str(v) for v in y], "mu": [str(v) for v in mu], "ok": okp and okd}

if __name__ == "__main__":
    res = json.load(open(sys.argv[1]))
    with Pool(4) as P:
        out = P.map(one, res)
    print(len(out), "rules; all certified:", all(o["ok"] for o in out), flush=True)
    json.dump(out, open(sys.argv[2], "w"))
