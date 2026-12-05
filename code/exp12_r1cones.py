"""exp12 (tema-03): which simplicial cones can occur in a fan with ray set exactly R_1 (n = 3)?
A cone spanned by three independent rays of R_1 can be a cone of such a fan only if no other ray of
R_1 lies in it (closed cone).  We list these 'empty' cones and check whether each lies in the cone
over one facet of the cube (facet-respecting).  Exact integer arithmetic."""
import itertools
from fractions import Fraction as Fr
from exp11_fans import solve3, det3
R = [p for p in itertools.product((-1, 0, 1), repeat=3) if max(map(abs, p)) == 1]
empty, cross_facet = 0, []
for a, b, c in itertools.combinations(R, 3):
    if det3(a, b, c) == 0:
        continue
    if any(min(solve3(a, b, c, r)) >= 0 for r in R if r not in (a, b, c)):
        continue
    empty += 1
    # facet-respecting: some coordinate j and sign s with s*x_j = 1 for all three rays
    if not any(all(s * r[j] == 1 for r in (a, b, c)) for j in range(3) for s in (1, -1)):
        cross_facet.append((a, b, c))
print("empty cones:", empty, " not inside one facet cone:", len(cross_facet))
print(cross_facet[:10])
