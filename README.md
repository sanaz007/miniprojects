# Thermal simulation mini projects

Scripted electronics-cooling models in Ansys Fluent 2024 R1, classic Ansys Icepak 24.1 and
Mechanical APDL. Each project builds its own mesh in Python, runs the solver from a Python
journal, and collects and plots the results with a convergence check on monitor flatness.

| Folder | Project |
|---|---|
| [project1](project1) | Liquid cold plate under a 700 W die: scripted hex mesh and Fluent conjugate heat transfer with water or 25 % propylene glycol |
| [project2](project2) | Air-cooled heatsink on a flip-chip BGA package, in Fluent and in classic Icepak, with a tool comparison |
| [project3](project3) | 2U server chassis airflow: fans with a P-Q curve, perforated bezel, failed-fan and bypass cases |
| [project4](project4) | Shared tools: results collector with convergence QA, mesh-independence study (Richardson / GCI), plots |
| [project5](project5) | TIM1, voids and contact resistance in Fluent; package warpage and TIM shear in Mechanical APDL |
| [project6](project6) | 2.5D GPU + HBM package: thermal crosstalk resistance matrix under an air heatsink or a liquid cold plate |

## Workflow

Each project follows the same steps (file names vary slightly per project):

```bash
python3 make_mesh.py ...                       # writes mesh/<name>.msh and a .json sidecar
fluent 3ddp -g -t8 -i cases/<case>.py          # inputs are environment variables, listed at the top of each case file
python3 collect.py results/*.json --out results/results.csv
python3 plot.py results/results.csv --outdir figures
```

Projects 2 and 3 also write classic Icepak projects (`make_icepak.py`), and project 5 writes
Mechanical APDL input files (`make_apdl.py`).

## Requirements

- Ansys Fluent 2024 R1 (Python journals use the settings API); classic Icepak 24.1 and Mechanical APDL for the projects that use them
- Python 3 with NumPy, pandas and Matplotlib
