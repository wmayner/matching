# Data

The figures are driven by a mix of small inputs in this repo and large
precomputed PyPhi outputs hosted in an external archive.

Small inputs are in `data/`:

| File | Used for |
|---|---|
| `environment_samples.pkl` | stimulus sequences sampled from each environment |
| `environment_samples_matching.pkl` | sample sequences for the matching figure (Fig 8) |
| `environment_samples_differentiation.pkl` | sample sequences for the differentiation figure (Fig 7) |
| `environment__perception_values.pkl` | perception value per sampled state, per (system, environment) |
| `environment__projection_perception_values.pkl` | perception value per perceptual projection |
| `environment_perception_values.pkl` | perception values across environments |
| `perception_values.pkl`, `perception_values.csv` | per-state perception values |
| `embedding_umap.pkl` | 2D UMAP layout for Φ-structure plots |
| `cmax_phi.pkl`, `cmax_perception.pkl`, `cmax_triggering_coefficient.pkl` | shared colour-scale maxima |

The large precomputed PyPhi outputs are archived on Zenodo
([10.5281/zenodo.20972063](https://doi.org/10.5281/zenodo.20972063)) and can be
downloaded with:

```bash
python scripts/download_data.py
```

This fetches `matching-data.tar.zst` (~8.5 GB), verifies its checksum, and extracts
it at the repository root, populating:

| Path | Size | Contents |
|---|---|---|
| `data/B1/` | ~8 GB | per-state φ-structures, perceptual analyses, substrate, TPMs for system B1 |
| `data/B2/` | ~8.5 GB | same, for system B2 |
| `data/environment__projections.pkl` | ~1.7 GB | full perceptual projections over the samples |

Each system directory (`data/B1`, `data/B2`) follows the layout expected by
`matching_figures/paths.py`:

```
data/<SYSTEM>/
  substrate.pkl
  dynamic_tpm.pkl
  triggered_tpm__tau-5.pkl
  triggered_states.pkl
  pattern_selection.pkl
  distinctions/
  structures/
  structures__filtered-relations/
  perceptual_analyses/
```

The `SYSTEM` switch and all of these subpaths are defined in
`matching_figures/paths.py` (`_LOAD_DIR = Path("data")`). The figure data directory
is selected by `paths.get_path(key, system=...)`.

## Regenerating the data

The data is the output of the IIT analysis pipeline. To regenerate it, run, in
order:

1. **Build the substrates** — with
   [`substrate_modeler`](https://github.com/bjorneju/substrate_modeler) (commit
   `64044c25`), run its `get_substrates_for_paper.ipynb`. Produces the substrate
   definitions and transition matrices.
2. **Triggered TPM** — propagate each input stimulus for τ = 5 elementary
   timesteps to obtain `triggered_tpm__tau-5.pkl` and `triggered_states.pkl`.
3. **Φ-structures** — run PyPhi over each triggered system state to produce the
   `structures/` and `structures__filtered-relations/` for each system.
4. **Perceptual analyses** — weight each structure by its triggering coefficients
   to produce `perceptual_analyses/`.

Note this is computationally expensive. PyPhi (`vendor/pyphi/`) is required —
see `vendor/pyphi/PROVENANCE.md`.
