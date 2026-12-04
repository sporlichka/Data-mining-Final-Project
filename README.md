# Gender Wage Gap — Data Mining Final Project

**Team:** Danis, Tastemir, Stanislav
**Problem:** quantify and explain the gender wage gap in US labor-market data.
**Dataset:** [Gender Pay Gap Dataset (Kaggle, fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/gender-pay-gap-dataset) → `CurrentPopulationSurvey.csv` (download separately; not committed, see `.gitignore`).
**Report:** [`docs/GPG-011_report.md`](docs/GPG-011_report.md) / `docs/GPG-011_report.pdf` (8 pages).
**Russian version of this content:** [`README.ru.md`](README.ru.md).

This README is a glossary/index. Each task has its own file in [`docs/`](docs/) with
the full write-up (description + proposed/applied solution). Start with
[GPG-001](docs/GPG-001.md) if you are new to the project.

## Progress

All modeling and results tasks (GPG-001–GPG-009) and the written report (GPG-011) are **done**. What's left:
the slide deck (GPG-010), finishing this README (GPG-012), and the contribution statement (GPG-013) — see the
Task Glossary below for the authoritative, per-task status.

## Setup

The project uses its own venv at `Data-mining-Final-Project/.venv` (Python 3.12), separate from any venv you may
have for other coursework in a parent folder — always activate **this** one before running anything here.

```bash
cd Data-mining-Final-Project

python -m venv .venv
.venv/Scripts/activate      # Windows (Git Bash: source .venv/Scripts/activate)
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

# Download CurrentPopulationSurvey.csv from the Kaggle link above
# and place it in the repo root (it is gitignored).
```

The GPG-006/007 run used `CurrentPopulationSurvey.csv` from the
[course mirror of the Kaggle archive](https://jacekmatulewski.fizyka.umk.pl/dydaktyka/r/dane_kaggle/GenderPayGapDataset.zip).
Its SHA-256 is `3d70143df0aee10de53aff3ed9fb7d544d73d297a05570c4ea0661ee44493767`.
The file is ignored by Git and may also be placed in `data/`.

### Run order

Run the notebooks in order (or the equivalent `scripts/gpg_modeling.py` commands where noted) from the repo root,
with the venv above active:

```bash
# 1. Preprocessing + feature engineering — writes data/processed/*.csv.gz and model_features*.json
jupyter lab notebooks/GPG-003_preprocessing.ipynb
jupyter lab notebooks/GPG-005_feature_engineering.ipynb

# 2. Baseline + 4-model comparison (GPG-006/GPG-007) — reads only the GPG-005 training matrix,
#    never touches the sealed test file
python scripts/gpg_modeling.py baseline
python scripts/gpg_modeling.py models

# 3. Tuning, overfitting check, and the single final test-set evaluation (GPG-008)
python scripts/gpg_modeling.py tune --regularized
python scripts/gpg_modeling.py final

# 4. Feature importance, error analysis, and the gender-gap decomposition (GPG-009)
python scripts/gpg_modeling.py results
```

Each step writes its metrics/results to `docs/results/` and its fitted model to `data/processed/models/`
(both reproducible from scratch, and the latter is gitignored). `docs/GPG-003.md` through `docs/GPG-009.md`
document exactly what each step decided and why; the generated CSVs back every number quoted there.

### Building the PDF report (GPG-011)

The written report (`docs/GPG-011_report.md`) is rendered to PDF with `pandoc` (installed into the venv as
`pypandoc-binary`, already in `requirements.txt` — no separate system install needed) using `xelatex` as the PDF
engine. `xelatex` itself needs a LaTeX distribution on `PATH`; this project was built against a user-level
(no-admin) **[MiKTeX](https://miktex.org/download)** basic install, which resolves missing LaTeX packages
automatically on first compile. Any TeX Live/MiKTeX install with `xelatex` works.

```bash
# one-time, after installing MiKTeX (or another TeX distribution) and adding its bin/ dir to PATH:
python -c "import pypandoc; pypandoc.convert_file('docs/GPG-011_report.md', 'pdf', outputfile='docs/GPG-011_report.pdf', extra_args=['--pdf-engine=xelatex'])"
```

Use `xelatex`, not `pdflatex` — the report's statistical notation (η, χ, ρ, ≥, ≈, …) needs Unicode support that
`pdflatex`'s default fonts don't have. `weasyprint` was tried as a LaTeX-free alternative and rejected: on
Windows it needs native GTK/Pango libraries that aren't installable via `pip` alone.

## File Structure

```
.
├── README.md                      # this file — glossary/index (English)
├── README.ru.md                   # Russian version of the project write-up
├── CurrentPopulationSurvey.csv    # dataset (gitignored, download manually)
├── requirements.txt               # pip dependencies for the project venv
├── report and slides/
│   ├── related files
├── docs/                          # one file per task: description + solution
│   ├── GPG-001.md … GPG-013.md
│   ├── GPG-011_report.md / .pdf   # the 5–8 page written report (GPG-011)
│   ├── results/                   # generated CSVs + per-notebook findings write-ups
│   ├── figures/                   # generated PNGs (GPG-004 EDA, GPG-005 feature engineering)
│   └── project-description/
│       └── description.md         # original assignment requirements
├── notebooks/                     # GPG-003 through GPG-008, one notebook per task
├── scripts/
│   ├── gpg_modeling.py            # GPG-006/007/008/009: baseline, 4 models, tuning, final eval, results
│   ├── explore_cps.py / explore_pandas.py / wage_gap_stats.py   # exploration scripts behind the docs numbers
└── data/processed/                # generated train/test matrices and fitted models (gitignored)
```

## Task Glossary

| Task | Title | Owner | Blocked by | Parallel with | Status | Doc |
|---|---|---|---|---|---|---|
| GPG-001 | Problem Definition & Research Questions | Danis | — (start here) | — | done | [docs/GPG-001.md](docs/GPG-001.md) |
| GPG-002 | Dataset Description | Danis | GPG-001 | GPG-003 | done | [docs/GPG-002.md](docs/GPG-002.md) |
| GPG-003 | Data Preprocessing | Tastemir (lead), Danis (design/review) | GPG-001 | GPG-002 | done | [docs/GPG-003.md](docs/GPG-003.md) |
| GPG-004 | Exploratory Data Analysis (EDA) | Tastemir (lead), Stanislav (stat. tests) | GPG-003 | — | done | [docs/GPG-004.md](docs/GPG-004.md) |
| GPG-005 | Feature Engineering | Danis + Stanislav | GPG-004 | — | done | [docs/GPG-005.md](docs/GPG-005.md) |
| GPG-006 | Baseline Model | Stanislav | GPG-005 | — | done | [docs/GPG-006.md](docs/GPG-006.md) |
| GPG-007 | Modeling (4+ models) | Stanislav (lead), Danis (code review) | GPG-006 | — | done | [docs/GPG-007.md](docs/GPG-007.md) |
| GPG-008 | Model Evaluation & Tuning | Danis | GPG-007 | — | done | [docs/GPG-008.md](docs/GPG-008.md) |
| GPG-009 | Results & Conclusions | Danis (lead), everyone contributes | GPG-008 | — | done | [docs/GPG-009.md](docs/GPG-009.md) |
| GPG-010 | Slides (10–15 slides) | Tastemir (lead) | GPG-009 | GPG-011 | not started | [docs/GPG-010.md](docs/GPG-010.md) |
| GPG-011 | Project Report (5–8 pages) | everyone together | GPG-009 | GPG-010 | done | [docs/GPG-011.md](docs/GPG-011.md), [docs/GPG-011_report.md](docs/GPG-011_report.md) |
| GPG-012 | README + Reproducibility | Danis | — | — | in progress | this file (`README.md`) |
| GPG-013 | Contribution Statement | everyone together | GPG-012 | — | in progress | [docs/GPG-013.md](docs/GPG-013.md) |

Run order generally follows the task IDs above (GPG-001 → … → GPG-013), except where the
"Parallel with" column marks two tasks that can run at the same time (GPG-002/GPG-003,
GPG-010/GPG-011).

## Key Facts (for quick reference)

- **Target variable:** `ln_realhrwage` (natural log of real hourly wage) — see
  [GPG-002](docs/GPG-002.md#target-variable) and [GPG-003](docs/GPG-003.md).
- **Key predictor:** `sex` / `female`.
- **Raw gender wage gap:** ~34% (mean `incwage`), ~31% (median `incwage`); on an hourly basis it narrowed from
  38.0% (1981) to 17.5% (2013) — see [GPG-004](docs/GPG-004.md).
- **Final model:** tuned histogram gradient boosting, test MAE 0.333 / RMSE 0.437 / R² 0.480 — see
  [GPG-008](docs/GPG-008.md).
- **Of the model-predicted gender gap, ~34% is explained** by observable characteristics (education, occupation,
  hours, experience, …); the remaining ~66% is unexplained by them — see [GPG-009](docs/GPG-009.md).
- **Missing values:** concentrated in `citizen` (87%), `nativity` (25.5%), `educ99`
  (25.4%), `union` (12.3%); everything else is fully populated.
- **Project type:** regression (wage prediction), per assignment Part 2.A.
