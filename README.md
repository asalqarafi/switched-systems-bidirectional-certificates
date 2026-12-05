# Bidirectional polyhedral certificates for switched linear systems

Code, exact certificates, figures and LaTeX sources for the article

> B. Almogadwy and A. Alqarafi, *Polyhedral Lyapunov Functions on Simplicial Fans without Convexity Constraints: Quantitative Completeness and Three-Outcome Rational Certificates for Switched Linear Systems* (submitted to *Mathematics*, MDPI).

The compiled manuscript is in `manuscript/main.pdf`.

## Contents

| Path | What it holds |
|---|---|
| `manuscript/` | LaTeX sources (MDPI class), bibliography, figures (`figures/*.pdf`, `*.png`) and the compiled PDF |
| `code/fanlp.py`, `code/certs.py`, `code/trichotomy.py` | Fans, barycentric lift, template LP, exact rational certificates, the three-outcome procedure |
| `code/verify_paper.py` | Re-checks every certificate and computable claim of the article in exact arithmetic |
| `code/exp*.py` | Experiments of Sections 5–7 (validation, convergence rate, mesh dependence, refinement rules, prescribed meshes) |
| `code/figures/` | One script per figure and `make_figures.sh` |
| `results/` | Outputs of the experiments and the exact certificates (JSON/text) |

## Reproducing

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python code/verify_paper.py          # exact checks; prints ALL OK
bash code/figures/make_figures.sh    # regenerates manuscript/figures/
```

The exhaustive searches in `code/exp11_*.py` and `code/exp12_*.py` are CPU-heavy (hours on several cores); their outputs are stored in `results/`.

## License

Code: MIT (see `LICENSE`). Manuscript text and figures: © the authors.
