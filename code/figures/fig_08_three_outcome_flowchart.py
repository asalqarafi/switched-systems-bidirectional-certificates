"""Figure 8: flow chart of Algorithm alg:three (three semantically distinct outputs).

No data: the diagram transcribes the pseudocode of Section sec:procedure. Colours follow the
fixed outcome mapping used in every figure: STABLE blue, TEMPLATE INFEASIBLE orange,
UNSTABLE aqua; border styles (solid, dotted, dashed) carry the same information in grey scale.

Every box and diamond is sized from the measured extent of its text plus a uniform inner
margin, and the column is stacked from those sizes, so no text can touch a border.
"""
from matplotlib.patches import FancyBboxPatch, Polygon
from figstyle import plt, save, TEXTWIDTH, BLUE, ORANGE, AQUA, INK, GRAY

FS = 8.5
XL = 10.0                 # data units across the figure width
UPI = XL / TEXTWIDTH      # data units per inch (same scale in x and y)
PADX, PADY = 0.22, 0.15   # uniform inner margin of boxes (data units)
GAP = 0.28                # vertical gap between consecutive elements of the main column

# --- measure text extents (inches -> data units) on a scratch figure
_f = plt.figure(figsize=(TEXTWIDTH, 4))
_r = _f.canvas.get_renderer()


def extent(text, ls=1.35):
    t = _f.text(0, 0, text, fontsize=FS, linespacing=ls)
    bb = t.get_window_extent(_r)
    t.remove()
    return bb.width / _f.dpi * UPI, bb.height / _f.dpi * UPI


T_IN = r"input: rational matrices $A_1,\dots,A_m$ of size $n\times n$;  $k=1$"
T_LIFT = "$K=2^{k-1}$: barycentric lift $M_1,\\dots,M_m$ on $\\Phi_K$\n(exact rational arithmetic)"
T_LP = "exact LP: maximise $t$ subject to\n$y\\geq\\mathbf{1}$,  $M_iy\\leq y-t\\mathbf{1}$ $(i=1,\\dots,m)$,  $t\\leq1$"
T_D1 = r"$t^\star>0$ ?"
T_TI = ("TEMPLATE INFEASIBLE on $\\Phi_K$ (recorded, no return):\nrational dual $\\mu^{(K)}$ certifying "
        "$\\lambda^*(\\Phi_K)\\geq1$,\na statement on the template inequalities,\nnot on the system")
T_D2 = "some word $w$, $|w|=k$,\nwith $\\rho(A_w)>1$ ?"
T_ST = "STABLE (return)\ngauge certificate $y$, rate $<1$\n$\\Rightarrow\\ \\hat\\rho<1$"
T_UN = "UNSTABLE (return)\nword $w$ with $\\rho(A_w)>1$\n$\\Rightarrow\\ \\hat\\rho>1$"

ext = {k: extent(v, 1.3 if k in ("D1", "D2") else 1.35)
       for k, v in dict(IN=T_IN, LIFT=T_LIFT, LP=T_LP, D1=T_D1, TI=T_TI, D2=T_D2, ST=T_ST, UN=T_UN).items()}
plt.close(_f)

W = max(ext[k][0] for k in ("IN", "LIFT", "LP", "TI")) + 2 * PADX     # common width of the main boxes
H = {k: ext[k][1] + 2 * PADY for k in ("IN", "LIFT", "LP", "TI", "ST", "UN")}
# a diamond with half-axes (a, b) contains the padded text rectangle (p, q) with the same relative
# margin at its corners when p/a + q/b = 1/1.1, i.e. a = 2.2 p, b = 2.2 q
DIA = {k: (2.2 * (ext[k][0] / 2 + PADX / 2), 2.2 * (ext[k][1] / 2 + PADY / 2)) for k in ("D1", "D2")}

# --- stack the main column from the top
order = [("IN", "box"), ("LIFT", "box"), ("LP", "box"), ("D1", "dia"), ("TI", "box"), ("D2", "dia")]
half = {k: (H[k] / 2 if kind == "box" else DIA[k][1]) for k, kind in order}
X = 0.45 + max(W, 2 * DIA["D2"][0]) / 2
y = -0.1
Y = {}
for k, _ in order:
    y -= half[k]
    Y[k] = y
    y -= half[k] + GAP
YLOOP = Y["D2"] - half["D2"] - 0.3              # the "no" branch leaves the second diamond downwards
bottom = YLOOP - 0.85                           # room for the loop label and the footer line
fig_h = -bottom / UPI

fig, ax = plt.subplots(figsize=(TEXTWIDTH, fig_h))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, XL); ax.set_ylim(bottom, 0.0); ax.axis("off")


def box(x, y, w, h, text, ec=INK, fc="white", ls="-", lw=0.9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.12",
                                ec=ec, fc=fc, ls=ls, lw=lw, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, zorder=3, linespacing=1.35)


def diamond(x, y, a, b, text):
    ax.add_patch(Polygon([(x - a, y), (x, y + b), (x + a, y), (x, y - b)], closed=True,
                         ec=INK, fc="white", lw=0.9, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, zorder=3, linespacing=1.3)


def arrow(p, q):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, shrinkA=0, shrinkB=0))


box(X, Y["IN"], W, H["IN"], T_IN)
box(X, Y["LIFT"], W, H["LIFT"], T_LIFT)
box(X, Y["LP"], W, H["LP"], T_LP)
diamond(X, Y["D1"], *DIA["D1"], T_D1)
box(X, Y["TI"], W, H["TI"], T_TI, ec=ORANGE, fc="#fdf0e9", ls=(0, (1.2, 1.2)), lw=1.6)
diamond(X, Y["D2"], *DIA["D2"], T_D2)
for (k1, _), (k2, _) in zip(order[:-1], order[1:]):
    arrow((X, Y[k1] - half[k1]), (X, Y[k2] + half[k2]))
ax.text(X + 0.12, (Y["D1"] - half["D1"] + Y["TI"] + half["TI"]) / 2, "no", fontsize=8, ha="left", va="center")

WO = max(ext["ST"][0], ext["UN"][0]) + 2 * PADX
XO = XL - 0.1 - WO / 2
box(XO, Y["D1"], WO, H["ST"], T_ST, ec=BLUE, fc="#eaf3fd", lw=1.6)
box(XO, Y["D2"], WO, H["UN"], T_UN, ec=AQUA, fc="#e5f7f2", lw=1.6, ls=(0, (5, 2)))
for k in ("D1", "D2"):
    x0, x1 = X + DIA[k][0], XO - WO / 2
    arrow((x0, Y[k]), (x1, Y[k]))
    ax.text((x0 + x1) / 2, Y[k] + 0.07, "yes", fontsize=8, ha="center", va="bottom")
# loop back: from the bottom vertex of the second diamond, down, left, up to the lift
xl = 0.15
ax.plot([X, X, xl, xl], [Y["D2"] - half["D2"], YLOOP, YLOOP, Y["LIFT"]], color=INK, lw=0.8, zorder=1)
arrow((xl, Y["LIFT"]), (X - W / 2, Y["LIFT"]))
ax.text(X + 0.12, YLOOP - 0.07, r"no: $k\leftarrow k+1$", fontsize=8, ha="left", va="top")
ax.text(xl, bottom + 0.25, r"Terminates if and only if $\hat\rho\neq1$; if $\hat\rho=1$, every level records "
        r"TEMPLATE INFEASIBLE and none returns.", fontsize=8, ha="left", va="center", color=GRAY)
assert X + W / 2 < XO - WO / 2 - 0.3 and X - W / 2 > xl + 0.1
print("main width %.2f, fig height %.2f in" % (W, fig_h))
save(fig, "fig_08_three_outcome_flowchart")
