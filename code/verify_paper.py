"""Independent exact verification of every certificate printed in the manuscript.
Rebuilds the barycentric lifts from scratch in Fractions and checks the stated numbers."""
import sys, itertools
from fractions import Fraction as Fr
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fanlp import Fan
from certs import exact_lift, verify_primal, verify_dual, word_product, spectral_radius_exceeds

ok_all = True
def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name} {extra}")

# --- Hadamard family, n = 2 and 4: l1 radii on Phi_1 at rate 1; CQLF dual identities
def hadamard(n):
    H = [[1]]
    while len(H) < n:
        H = [r + r for r in H] + [r + [-v for v in r] for r in H]
    return H
for n in (2, 4):
    H = hadamard(n)
    As = [[[H[k][j] if i == k else 0 for j in range(n)] for i in range(n)] for k in range(n)]
    F = Fan(n, 1); Mex = exact_lift(F, As)
    y = [Fr(sum(abs(v) for v in r)) for r in F.rays]
    ok, worst = verify_primal(Mex, y, Fr(1))
    report(f"Hadamard n={n}: l1 radii in T(Phi_1,1)", ok and worst == 1, f"max ratio {worst}")
    S1 = [[sum(As[k][i][a] * H[k][a] * H[k][b] * As[k][j][b] for k in range(n) for a in range(n) for b in range(n))
           for j in range(n)] for i in range(n)]
    S2 = [[sum(H[k][i] * H[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    report(f"Hadamard n={n}: sum A R A^T = n^2 I and sum R = n I",
           S1 == [[n * n * (i == j) for j in range(n)] for i in range(n)] and
           S2 == [[n * (i == j) for j in range(n)] for i in range(n)])
    rho_ok = all(abs(H[k][k]) == 1 for k in range(n))
    report(f"Hadamard n={n}: rho(A_k) = 1", rho_ok)

# --- Example (b): A1 = 2/3 [[1,-1],[0,1]], A2 = 2/3 [[1,1],[-1,-1]]
a = Fr(2, 3)
As = [[[a * v for v in r] for r in M] for M in ([[1, -1], [0, 1]], [[1, 1], [-1, -1]])]
F2 = Fan(2, 2); Mex2 = exact_lift(F2, As)
table = {(1, 1): 77, (1, Fr(1, 2)): 58, (1, 0): 39, (1, Fr(-1, 2)): 42, (1, -1): 57,
         (Fr(1, 2), 1): 58, (0, 1): 39, (Fr(-1, 2), 1): 48}
full = {}
for (u, v), val in table.items():
    full[(Fr(u), Fr(v))] = val; full[(-Fr(u), -Fr(v))] = val
y = [Fr(full[(Fr(r[0], 2), Fr(r[1], 2))]) for r in F2.rays]
ok, worst = verify_primal(Mex2, y, Fr(76, 77))
report("Example (b): integer radii on Phi_2 with rate 76/77", ok, f"max ratio {worst}")
F1 = Fan(2, 1); Mex1 = exact_lift(F1, As)
mu = [[Fr(0)] * len(F1.rays) for _ in range(2)]
mu[0][F1.index[(-1, 1)]] = Fr(2000, 3003); mu[1][F1.index[(-1, 0)]] = Fr(1003, 3003)
ok, kind = verify_dual(Mex1, mu, Fr(1))
report("Example (b): dual on Phi_1 at lambda=1", ok, kind)


# --- Corollary (computable fan size) for example (b), lambda = 19/20
def mm(X, Y): return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
lev = [[[Fr(1), Fr(0)], [Fr(0), Fr(1)]]]; cs = [Fr(1)]; lamc = Fr(19, 20)
for j in range(1, 14):
    lev = list({tuple(map(tuple, P)): P for P in [mm(Ai, P) for P in lev for Ai in As]}.values())
    cs.append(max(max(sum(abs(v) for v in row) for row in P) for P in lev))
first = min(j for j in range(1, 14) if cs[j] <= lamc ** j)
Cc = max(cs[r] / lamc ** r for r in range(first))
report("Corollary computable: b=13, c_13=2^18/3^12, C=128000/61731, K_cert=40",
       first == 13 and cs[13] == Fr(2**18, 3**12) and Cc == Fr(128000, 61731) and int(Cc * lamc / (1 - lamc)) + 1 == 40)


# finite-horizon norm W_13: check W(A_i x) <= lam W(x) exactly at 300 random rational points
import random
random.seed(7)
words = [[[Fr(1), Fr(0)], [Fr(0), Fr(1)]]]; layers = [words]
for j in range(1, 13):
    layers.append(list({tuple(map(tuple, P)): P for P in [mm(Ai, P) for P in layers[-1] for Ai in As]}.values()))
def W(x):
    return max(max(abs(P[0][0]*x[0]+P[0][1]*x[1]), abs(P[1][0]*x[0]+P[1][1]*x[1])) / lamc**j for j, L in enumerate(layers) for P in L)
okW = True
for _ in range(300):
    x = (Fr(random.randint(-50, 50), random.randint(1, 20)), Fr(random.randint(-50, 50), random.randint(1, 20)))
    if x == (0, 0): continue
    wx = W(x)
    for Ai in As:
        y2 = (Ai[0][0]*x[0]+Ai[0][1]*x[1], Ai[1][0]*x[0]+Ai[1][1]*x[1])
        okW &= W(y2) <= lamc * wx and wx <= Cc * max(abs(x[0]), abs(x[1]))
report("finite-horizon norm W_13: W(A_i x) <= (19/20) W(x) and W <= C||x|| at 300 rational points", okW)

# --- golden pair two-sided: rho(A1 A2) = phi^2 (word witness for JSR >= phi)
G = [[[1, 1], [0, 1]], [[1, 0], [1, 1]]]
P = word_product(G, [0, 1])
report("golden pair: rho(A1A2) > 2.618 and < 2.619",
       spectral_radius_exceeds(P, Fr(2618, 1000)) and not spectral_radius_exceeds(P, Fr(2619, 1000)))

# --- Proposition (refinement can increase the value): exact certificates in results/monotonicity/certs
import json, os
CD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'monotonicity', 'certs')
def load_pair(name):
    d = json.load(open(os.path.join(CD, name)))
    Aex = [[[Fr(v, d['den']) for v in row] for row in A] for A in d['A']]
    n = len(Aex[0]); E1 = exact_lift(Fan(n, d['K1']), Aex); E2 = exact_lift(Fan(n, d['K2']), Aex)
    okp, w = verify_primal(E1, [Fr(v) for v in d['y']], Fr(d['lamP']))
    okd, kind = verify_dual(E2, [[Fr(v) for v in mu] for mu in d['mu']], Fr(d['lamD']))
    return okp and all(Fr(v) >= 1 for v in d['y']), okd and kind == 'strict', Fr(d['lamP']), Fr(d['lamD']), d
okp, okd, lp, ld, d = load_pair('cex_n2_K2_K3.json')
report("non-monotone n=2, A=[[2,1],[-2,2]]: lam*(Phi_2) <= 123/50 < 247/100 <= lam*(Phi_3)",
       okp and okd and lp == Fr(123, 50) and ld == Fr(247, 100) and d['A'] == [[[2, 1], [-2, 2]]] and (d['K1'], d['K2']) == (2, 3))
B = [[-1, 0, -1], [-1, 0, 2], [2, 0, 2]]
FB1 = Fan(3, 1); EB1 = exact_lift(FB1, [B])
yB = [Fr(25 * abs(r[0] + r[2])) if r[0] + r[2] != 0 else (Fr(5) if r[0] != 0 else Fr(2)) for r in FB1.rays]
ok, worst = verify_primal(EB1, yB, Fr(6, 5))
report("non-monotone n=3, B: explicit integer radii on Phi_1 at rate 6/5", ok, f"max ratio {worst}")
FB2 = Fan(3, 2); EB2 = exact_lift(FB2, [B])[0]
ra, rb, rc, rd, re_ = (0, 2, 1), (-1, 2, 2), (-1, 2, 0), (-1, 2, 1), (1, 1, -2)      # rays of Phi_2 scaled by 2
neg = lambda r: tuple(-v for v in r); ix = FB2.index
rowd = lambda r: {FB2.rays[s]: c for s, c in EB2[ix[r]].items()}
cyc = (rowd(ra) == {rb: 1} and rowd(rc) == {re_: 1} and rowd(rb) == {rc: Fr(1, 2), rd: Fr(1, 2), ra: Fr(3, 2)}
       and rowd(re_) == {neg(rc): Fr(1, 2), neg(rd): Fr(1, 2), neg(ra): Fr(3, 2)}
       and rowd(neg(ra)) == {neg(rb): 1} and rowd(neg(rc)) == {neg(re_): 1}
       and rowd(neg(rb)) == rowd(re_) and rowd(neg(re_)) == rowd(rb))
report("non-monotone n=3, B: cycle Ba=b, Bb=c/2+d/2+3a/2, Bc=e, Be=-Bb on Phi_2", cyc)
# rational Collatz-Wielandt vector: x = 5 on +-a, +-c and 7 on +-b, +-e gives M x >= (7/5) x  (sqrt2 > 7/5)
xv = [Fr(0)] * len(FB2.rays)
for r in (ra, rc): xv[ix[r]] = xv[ix[neg(r)]] = Fr(5)
for r in (rb, re_): xv[ix[r]] = xv[ix[neg(r)]] = Fr(7)
cw = all(sum(c * xv[s] for s, c in EB2[k].items()) >= Fr(7, 5) * xv[k] for k in range(len(xv)))
# the same with x^2-values: rows a, c give x_b = sqrt2 * 1, rows b, e give 3/2 + 1/2 = 2 = sqrt2 * sqrt2
report("non-monotone n=3, B: M x >= (7/5) x on Phi_2 (Collatz-Wielandt), and 6/5 < 7/5", cw)
okp, okd, lp, ld, d = load_pair('cex_n3_B_K1_K2.json')
report("non-monotone n=3, B: stored certificates lam*(Phi_1) <= 21/20, lam*(Phi_2) >= 7/5", okp and okd and lp == Fr(21, 20) and ld == Fr(7, 5) and d['A'] == [B])
okp, okd, lp, ld, d = load_pair('cex_n3_B_K1_K3.json')
report("non-monotone n=3, B: lam*(Phi_3) >= 23/20", okd and ld == Fr(23, 20) and d['A'] == [B] and d['K2'] == 3)
d4 = json.load(open(os.path.join(CD, 'cert_n3_B_K4_primal.json')))
ok, worst = verify_primal(exact_lift(Fan(3, 4), [B]), [Fr(v) for v in d4['y']], Fr(21, 20))
report("non-monotone n=3, B: lam*(Phi_4) <= 21/20 (386 rays)", ok and d4['A'] == B and all(Fr(v) >= 1 for v in d4['y']), f"max ratio {worst}")
okp, okd, lp, ld, d = load_pair('cex_n3_C_K2_K4.json')
report("nilpotent C: lam*(Phi_2) <= 1/100 < 49/100 <= lam*(Phi_4)", okp and okd and lp == Fr(1, 100) and ld == Fr(49, 100) and (d['K1'], d['K2']) == (2, 4))
okp, okd, lp, ld, d = load_pair('cex_n3_P_K1_K2.json')
report("second n=3 example [[1,0,1],[-2,-1,2],[1,-1,0]]: lam*(Phi_1) <= 1713/1000 < 343/200 <= lam*(Phi_2)", okp and okd and lp == Fr(1713, 1000) and ld == Fr(343, 200))

# printed integer witnesses of Proposition (refinement can increase the value), item (1)
A2 = [[2, 1], [-2, 2]]
G2, G3 = Fan(2, 2), Fan(2, 3); N2, N3 = exact_lift(G2, [A2])[0], exact_lift(G3, [A2])[0]
yt = {(2, 2): 1792, (2, 1): 1509, (2, 0): 1469, (2, -1): 1488, (2, -2): 1806, (1, 2): 1227, (1, -2): 1220, (0, 2): 1000}
mt = {(3, 3): 789, (3, 2): 1184, (3, 1): 1321, (3, 0): 1496, (3, -1): 1313, (3, -2): 890, (3, -3): 1210,
      (2, 3): 1634, (2, -3): 1479, (1, 3): 2928, (1, -3): 3202, (0, 3): 4041}
yy = [Fr(yt[r] if r in yt else yt[tuple(-v for v in r)]) for r in G2.rays]
mm_ = [Fr(mt[r] if r in mt else mt[tuple(-v for v in r)]) for r in G3.rays]
resp = min(Fr(123, 50) * yy[k] - sum(c * yy[s] for s, c in N2[k].items()) for k in range(len(yy)))
outd = [-Fr(247, 100) * v for v in mm_]
for k, row in enumerate(N3):
    for s, c in row.items(): outd[s] += c * mm_[k]
report("non-monotone n=2: printed integer y on Phi_2 (residual >= 21/50) and mu on Phi_3 (residual >= 317/100)",
       resp == Fr(21, 50) and min(outd) == Fr(317, 100), f"min residuals {resp}, {min(outd)}")

# --- Section 5 (refinement that preserves the value; fixed families), exp11
from exp11_fans import freud, octa, ujack, bary, refines, prim
from exp11_adapted import face_fan_gauge, adapted_fan, verify as verify_fan
from exp11_universal import planes_of, arrangement_fan
from exp11_fans import stellar
C11 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'monotonicity', 'exp11', 'certs')
F1 = freud(1)
yB = []
for r in F1.rays:
    s_ = r[0] + r[2]
    yB.append(Fr(25 * abs(s_)) if s_ != 0 else (Fr(5) if r[0] != 0 else Fr(2)))
GB, facB = face_fan_gauge(F1, yB)
Psi, _, _ = adapted_fan(F1, yB)
okc = Psi.check_complete()[0]
ok, worst = verify_fan(Psi, [GB(r) for r in Psi.rays], Fr(6, 5), B)
report("adapted fan of B on the 26 rays of Phi_1: complete, G_y feasible at 6/5", okc and ok and len(facB) == 18 and len(Psi.rays) == 26, f"max ratio {worst}")
P2 = Psi
for r in freud(2).rays:
    P2 = stellar(P2, r)
ok, worst = verify_fan(P2, [GB(r) for r in P2.rays], Fr(6, 5), B)
report("stellar refinement on the 98 rays of Phi_2: refines Psi, G_y feasible at 6/5 (< sqrt2 <= lam*(Phi_2))",
       ok and P2.check_complete()[0] and refines(P2, Psi)[0] and {prim(r) for r in P2.rays} == {prim(r) for r in freud(2).rays}, f"max ratio {worst}")
U1, ncell = arrangement_fan(F1, planes_of([prim(r) for r in F1.rays]))
ok, worst = verify_fan(U1, [GB(r) for r in U1.rays], Fr(6, 5), B)
report("universal arrangement H(R_1): 25 planes, 336 cells, fan complete, refines Phi_1 and Psi, G_y feasible at 6/5",
       ok and ncell == 336 and U1.check_complete()[0] and refines(U1, F1)[0] and refines(U1, Psi)[0], f"max ratio {worst}")
import exp11_certs
for name, desc in (('octa_O2_O4', 'octahedral: lam*(O_2) <= 21/20 < 6/5 <= lam*(O_4)'),
                   ('octa_O3_O6_nilpotent', 'octahedral, nilpotent A: lam*(O_3) <= 1/100 < 3/10 <= lam*(O_6)'),
                   ('ujack_UJ1_UJ2', 'Union Jack: lam*(UJ_1) <= 21/20 < 23/20 <= lam*(UJ_2)'),
                   ('bary_P', 'barycentric: lam*(bary^1) <= 4790/2801 < 15245/8914 <= lam*(bary^2)')):
    d = json.load(open(os.path.join(C11, name + '.json')))
    Fc, Ff = exp11_certs.fam(d['coarse']), exp11_certs.fam(d['fine'])
    a_, b_ = Fr(d['a']), Fr(d['b'])
    okp, _ = verify_primal([Fc.lift(d['A'], exact=True)], [Fr(v) for v in d['y']], a_)
    okd, kind = verify_dual([Ff.lift(d['A'], exact=True)], [[Fr(v) for v in d['mu']]], b_)
    nest = refines(Ff, Fc)[0] and Fc.check_complete()[0] and Ff.check_complete()[0]
    report(desc, okp and okd and a_ < b_ and nest and all(Fr(v) >= 1 for v in d['y']), f"A={d['A']}")
A3 = [[1, 0, 1], [-1, 0, 1], [-1, 0, -1]]
A3c = [[sum(A3[i][k] * A3[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
A3c = [[sum(A3c[i][k] * A3[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
report("octahedral nilpotent example: A^3 = 0", A3c == [[0] * 3] * 3)

# grid-restricted universal refinement: fan with ray set exactly R_30 refining H(R_1) (about 4 min)
from exp11_grid import build_grid_fan
_info = {}
F1g, Ug, K2g, gridg = build_grid_fan(_info)
ok, worst = verify_fan(Ug, [GB(r) for r in Ug.rays], Fr(6, 5), B)
report("fan on exactly the rays of Phi_30 refining H(R_1): 21602 rays, 43200 cones, complete, refines Phi_1, G_y feasible at 6/5",
       ok and K2g == 30 and len(Ug.rays) == 21602 and len(Ug.cones) == 43200 and set(Ug.rays) == set(gridg)
       and Ug.check_complete()[0] and refines(Ug, F1g)[0], f"max ratio {worst}")

# --- Section 5.3 (prescribed meshes), exp12
from exp12_period2 import rule_fan
from exp12_checker import checker
from exp12_rankone import edge_polytope, h as h_rank, interp
import collections
C12 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'monotonicity', 'exp12')
A5 = [[-2, -2, -1], [1, 0, 2], [-2, -2, 1]]
A5p = [[-2, -2, 1], [1, 0, -2], [2, 2, 1]]
P2c = json.load(open(os.path.join(C12, 'period2_certs.json')))
okr, cnt = True, collections.Counter()
for d in P2c:
    Fc, Ff = rule_fan(1, d['rule']), rule_fan(2, d['rule'])
    a_, b_ = Fr(d['a']), Fr(d['b'])
    okp, _ = verify_primal([Fc.lift(d['A'], exact=True)], [Fr(v) for v in d['y']], a_)
    okd, _ = verify_dual([Ff.lift(d['A'], exact=True)], [[Fr(v) for v in d['mu']]], b_)
    nest = refines(Ff, Fc)[0] and Fc.check_complete()[0] and Ff.check_complete()[0]
    okr &= okp and okd and a_ < b_ and nest and d['A'] in (A5, A5p)
    cnt[str(d['A'])] += 1
report("Prop. periodic: all 3^6 nested period-two cell rules increase from K=1 to K=2 (exact y, mu; A_5: 648, A_5': 81)",
       okr and len({d['rule'] for d in P2c}) == 729 and cnt[str(A5)] == 648 and cnt[str(A5p)] == 81)
S48 = []
for pm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        S48.append([[sg[i] if pm[i] == j else 0 for j in range(3)] for i in range(3)])
def conj(S, A):
    ST = [list(r) for r in zip(*S)]
    m = lambda X, Y: [[sum(X[i][k] * Y[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return m(m(ST, A), S)
report("A_5' is conjugate to A_5 by a signed permutation", any(conj(S, A5) == A5p for S in S48))
E12 = json.load(open(os.path.join(C12, 'exp12_certs.json')))
C1c, C2c = checker(1), checker(2)
d = E12['checker'][0]
okp, _ = verify_primal([C1c.lift(A5, exact=True)], [Fr(v) for v in d['y']], Fr(201, 100))
okd, _ = verify_dual([C2c.lift(A5, exact=True)], [[Fr(v) for v in d['mu']]], Fr(101, 50))
report("checkerboard: C_2 refines C_1 and Phi_1, lam*(C_1;A_5) <= 201/100 < 101/50 <= lam*(C_2;A_5)",
       okp and okd and d['A'] == A5 and refines(C2c, C1c)[0] and refines(C2c, F1)[0] and C2c.check_complete()[0])
# rank-one nesting example: Phi_1 = -Phi_1, Psi_2 does not refine Phi_1, values 1 versus 7
keys = edge_polytope(F1.rays, (1, 0, -1), (1, 0, 0))
v = (Fr(1), Fr(0), Fr(-2, 3)); v = tuple(x / h_rank(keys, v) for x in v); mv = tuple(-x for x in v)
symm = {frozenset(F1.rays[i] for i in c) for c in F1.cones} == {frozenset(tuple(-x for x in F1.rays[i]) for i in c) for c in F1.cones}
report("rank-one family: Phi_1 centrally symmetric, Psi_2 does not refine it, I[h](+-v) = 1 on Phi_1 and 7 on Psi_2",
       symm and not refines(P2, F1)[0] and interp(F1, keys, v) == interp(F1, keys, mv) == 1 and interp(P2, keys, v) == interp(P2, keys, mv) == 7)
# crossings of 2-cones of R_1 and the three witnesses of Corollary thirty
cr = json.load(open(os.path.join(C12, 'crossings.json')))['1']
norms = collections.Counter(max(abs(int(x)) for x in l.strip('()').split(',')) for l in cr)
ok3 = True
W = [((1, 1, 2), [((-1, -1, 0), 1), ((1, 1, 1), 2)], [((-1, 1, 0), 1), ((1, 0, 1), 2)]),
     ((-3, -2, -1), [((-1, -1, -1), 2), ((-1, 0, 1), 1)], [((-1, -1, 0), 2), ((-1, 0, -1), 1)]),
     ((5, 3, 1), [((1, 0, -1), 2), ((1, 1, 1), 3)], [((1, -1, 1), 1), ((1, 1, 0), 4)])]
def cross(u, w): return (u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0])
for dd, P, Q in W:
    for pair in (P, Q):
        ok3 &= tuple(sum(cf * r[i] for r, cf in pair) for i in range(3)) == dd and all(cf > 0 for _, cf in pair)
        ok3 &= all(max(abs(x) for x in r) == 1 for r, _ in pair)
    ok3 &= cross(cross(P[0][0], P[1][0]), cross(Q[0][0], Q[1][0])) != (0, 0, 0)
report("crossings of R_1: 168 directions outside R_1 with primitive norms 2/3/5 = 48/72/48; witnesses (1,1,2), (-3,-2,-1), (5,3,1) valid",
       ok3 and len(cr) == 168 and norms == {2: 48, 3: 72, 5: 48})
okv = True
for name, F, val in (("Phi_1", F1, Fr(29, 9)), ("Phi_2", freud(2), Fr(19, 9)), ("Phi_4", freud(4), Fr(14, 9))):
    vals = [interp(F, edge_polytope(F1.rays, s, t), (-3, -2, -1)) / h_rank(edge_polytope(F1.rays, s, t), (-3, -2, -1))
            for s, t in (((-1, -1, -1), (-1, 0, 1)), ((-1, -1, 0), (-1, 0, -1)))]
    okv &= max(vals) == val
report("crossing (-3,-2,-1): max_k I[h_k](d)/h_k(d) = 29/9, 19/9, 14/9 on Phi_1, Phi_2, Phi_4", okv)

# --- figures: every \label{fig:...} is referenced and every included file exists ---
import re as _re, glob as _glob
_man = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manuscript")
_tex = "".join(open(f).read() for f in [os.path.join(_man, "main.tex")] + sorted(_glob.glob(os.path.join(_man, "sections", "*.tex"))))
_tex = _re.sub(r"(?<!\\)%.*", "", _tex)
_labels = _re.findall(r"\\label\{(fig:[^}]+)\}", _tex)
_refs = set(_re.findall(r"\\(?:ref|cref|Cref|autoref)\{(fig:[^}]+)\}", _tex))
_incl = _re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", _tex)
_missing = [f for f in _incl if not os.path.isfile(os.path.join(_man, f))]
_orphan = [l for l in _labels if l not in _refs]
_broken = [r for r in _refs if r not in _labels]
report("figures: %d labels, all referenced, %d included files exist, no ref to a missing fig label" % (len(_labels), len(_incl)),
       len(_labels) >= 8 and not _orphan and not _missing and not _broken and len(_labels) == len(set(_labels)),
       "orphan=%s missing=%s broken=%s" % (_orphan, _missing, _broken))

print("ALL OK" if ok_all else "SOME FAILED")
