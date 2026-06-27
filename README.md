# Intrinsic meaning, perception, and matching

Code and figures for:

> **Intrinsic meaning, perception, and matching**
> William G. P. Mayner, Bjørn Erik Juel, Giulio Tononi
> https://arxiv.org/abs/2412.21111

## Repository layout

```
matching/                   core library: matching, perception, triggering, dynamics
matching_figures/           figure helpers: data loading, paths, plotting, themes
vendor/pyphi/               version-pinned PyPhi

fig-01-model.ipynb          one notebook per manuscript figure
…
fig-08-matching.ipynb
pipeline/                   notebooks that generate the data under data/
stats/                      Fig 8 statistics: ANOVA + Tukey (R notebook + Python script)

data/                       small inputs (large data fetched separately; see DATA.md)
figures/                    output directory for generated figures
scripts/                    utilities (download_data.py)
```

## Figures

| Notebook | Manuscript figure |
|---|---|
| `fig-01-model.ipynb` | substrate models and their dynamics |
| `fig-02-unfolding.ipynb` | Φ-structure and intrinsic meaning (disconnected state) |
| `fig-03-triggering.ipynb` | connectedness and triggering coefficients |
| `fig-04-perception.ipynb` | perceptual structures and perceptual richness |
| `fig-05-interpretation.ipynb` | perception as interpretation |
| `fig-06-representation.ipynb` | perception and representation |
| `fig-07-differentiation.ipynb` | perceptual differentiation |
| `fig-08-matching.ipynb` | matching across environments (with ANOVA / Tukey statistics) |

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/). It requires **Python 3.10
with pandas < 2 / numpy < 2** — the data pickles cannot be unpickled under
pandas ≥ 2. `uv` reads `.python-version` and fetches Python 3.10 automatically.

```bash
uv sync
```

PyPhi is pinned under `vendor/pyphi/`. See [`vendor/pyphi/PROVENANCE.md`](vendor/pyphi/PROVENANCE.md).

PyPhi depends on [`graphillion`](https://github.com/takemaru/graphillion), a C
extension that links against the GNU OpenMP runtime (`libgomp`):

```bash
brew install gcc          # macOS — provides libgomp
# Linux: install libgomp (e.g. apt install libgomp1)
```

## Data

Small inputs are under `data/`. The large PyPhi outputs are hosted in an
external archive:

```bash
python scripts/download_data.py
```

See [`DATA.md`](DATA.md) for the data layout and for how to regenerate it.

## Running

Open any `fig-0N-*.ipynb` and run it top to bottom; figures are written to
`figures/`. The target system (B1 or B2) is set by `SYSTEM` in
`matching_figures/paths.py`.

The notebooks load precomputed results by default. Each expensive step is guarded
by a `RECOMPUTE = False` flag; set it to `True` to regenerate from the per-state
data.

## Statistics (Fig 8)

`fig-08-matching.ipynb` writes the per-trial matching differences to
`stats/matching_max_difference.csv`. The two-way ANOVA (system × environment) and
post-hoc Tukey comparisons are in `stats/`, as an R notebook
(`matching-anova.ipynb`) and a Python script:

```bash
uv run python stats/matching_anova.py
```

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

GPLv3 (see [`LICENSE`](LICENSE)). PyPhi, under `vendor/pyphi/`, is also GPLv3.
