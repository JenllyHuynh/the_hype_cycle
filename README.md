# The Hype Cycle: Agent-Based Simulation of FOMO, Trend Diffusion, and Speculative Resale

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)

> **Preprint:** *The Hype Cycle: Agent-Based Simulation of FOMO, Trend Diffusion, and Speculative Resale* — Kim-Hue Huynh (2026).
>
> Zenodo DOI: [10.5281/zenodo.25110098](https://doi.org/10.5281/zenodo.25110098) (reserved until the record is published).
>
> Vietnamese version: [README.vi.md](README.vi.md)

## Overview

This repository contains the Python agent-based model (ABM), experimental suite, validation tests, and analysis scripts accompanying the preprint **The Hype Cycle**. The simulator couples a Watts–Strogatz small-world social network ($N=1000$, $k=10$, rewiring $0.1$), a temporary celebrity shock, a global social-media amplifier, quality-dependent post-purchase retention, and separate primary and secondary resale markets.

A decision-level **local counterfactual** flags each filled purchase as FOMO-dependent (`fomo_dependent`) when removing social, celebrity, and scarcity utility would eliminate the bid, keeping buying purpose (`use` vs. `speculative`) separate from external pressure.

### Key Findings (50 Paired Seed Blocks, 95% Bootstrap CIs)

- **Cluster 1 (Diffusion — A–D):** The celebrity shock raises cumulative use adoption at shock end ($t_e=30$) by **+45.5 pp** under dynamic pricing and **+27.6 pp** under a fixed quote ($P_t = F = 75$), whereas the media–celebrity interaction on post-shock active AUC under dynamic pricing is **0.013** (95% CI spanning zero).
- **Cluster 2 (Scarcity, Resale & Affordability — E, F, I):** Under five-wave supply ($w_R=30$), enabling resale adds **42.3** secondary trades/run at normal supply and **7.1** at low supply. Experiment I separates cash constraints from perceived price cost ($w_P$).
- **Cluster 3 (Hype vs. Quality — G):** Improving retention quality ($q_{\text{ret}}$) increases post-shock active AUC by **+0.434**, whereas raising Fair Value ($q_{\text{value}}$) alone shifts mean trade price by **+9.19** model price units with negligible effect on post-shock activity.
- **Cluster 4 (Matched Adoption, Different Motivation — H):** Matched preference- vs. shock-leaning profiles differ by **0.29 pp** in mean adoption at $t_e$ but by **35.0 pp** in pre-$t_e$ FOMO dependence. Equalizing post-shock preference weights ($w_I=1.3$) leaves a **−0.253** post-shock AUC gap (**−0.238** from the opening active cohort at $t_e$).

## Installation (Python >= 3.12)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The test suite verifies 30 logical and invariant checks (stockout, price reversion, fee settlement, delayed listing, unit conservation, reproducibility, strict utility thresholds, FOMO counterfactual, exposure timing, lifecycle transitions, and source priority).

## Running Experiments

### Quick runs for Clusters 1–4

```bash
# Quick runs on seeds 0–7; increase --seeds for a larger simulation batch
python -m the_hype_cycle.main --cluster 1 --seeds 8 --out outputs/demo   # A–D: media x celebrity
python -m the_hype_cycle.main --cluster 2 --seeds 8 --out outputs/demo   # E–F: supply x reseller
python -m the_hype_cycle.main --cluster 3 --seeds 8 --out outputs/demo   # G: hype vs. quality
python -m the_hype_cycle.main --cluster 4 --seeds 8 --out outputs/demo   # H: matched adoption
```

### Diagnostics, Matching Pilots, and Price Sensitivity Sweep

```bash
# Cluster 2 release diagnostic (one-shot vs. five-wave, w_R = 12 vs. 30; seeds 100–114)
python -m the_hype_cycle.main --pilot cluster2 --out outputs/pilot

# Experiment H tuning (seeds 100–114) and default CLI evaluation (seeds 200–214)
python -m the_hype_cycle.main --pilot h --out outputs/pilot
python -m the_hype_cycle.main --pilot h-eval --locked outputs/pilot/h_locked_pair.json --out outputs/h

# Experiment I price sensitivity sweep (default CLI seeds 300–314; both axes or one)
python -m the_hype_cycle.main --pilot i --out outputs/i
python -m the_hype_cycle.main --pilot i --axis budget --out outputs/i
python -m the_hype_cycle.main --pilot i --axis w_price --out outputs/i
```

Cluster runs write `clusterN_runs.csv`, median summaries, and trajectory plots to `--out`. The paper's seed batches, paired contrasts, robustness results, and configuration manifests are in [`outputs/full_50`](outputs/full_50/). The seed ranges below describe those saved results. The companion LaTeX project contains `scripts/make_tables.py`, which takes the path to that saved results directory.

## Repository Structure

```text
src/the_hype_cycle/
  config.py            Configuration dataclasses and default parameters
  rng.py               Keyed RNG streams by (block, stream, tick, agent)
  agents/              Agent traits, state, bids, trades, and population generation
  network/             Watts–Strogatz small-world graph and per-agent exposure
  events/              Celebrity shock schedule and social-media amplification
  market/              Log-gap pricing, scarcity, momentum forecast/ROI, secondary book, conservation
  simulation/          6-step tick engine, FOMO counterfactual, and lifecycle tracker
  metrics/             TickMetrics, milestones, and derived summary metrics
  experiments/         Scenario builders for Clusters 1–4 (A–D, E–F, G, H) and Experiment I
  analysis/            Paired contrasts, 4,000-draw bootstrap CIs, sensitivity sweeps, H matching
  visualization/       Multi-panel trajectory and sweep plots
  main.py              Command-line entry point
tests/                 Logical, invariant, cohort, and experiment validation tests (30 tests)
```

## Design Notes & Conventions

- **Seed blocks:** Clusters 1–3 use seeds `0–49`; release diagnostic and H pilot tuning use `100–114`; H evaluation uses `200–249`; Experiment I uses `300–329`; paired robustness checks reuse baseline blocks `0–14`.
- **Cluster 1 stock:** Uses $S_{\text{init}} = S_{\text{ref}} = 700$ to avoid adoption hitting supply ceilings while documenting the early price-drop effect via a fixed-quote ($P_t = F = 75$) diagnostic.
- **Cluster 2 supply:** Defaults to five-wave releases (ticks `0, 12, 16, 20, 24`) and $w_R = 30$; one-shot supply exhausts primary stock before the ROI threshold is reached.
- **Experiment H timing:** "Opening of $t_e$" equals the close of tick $t_e - 1$ ($t_e = 30$). Post-shock active AUC is computed over ticks `30–69` and decomposes exactly as `auc_cohort_te + auc_new_adopters = post_shock_active_auc`. The locked pair is $(w_I, C_0) = (1.6, 0.30)$ vs. $(1.0, 0.75)$, with the common-weight branch setting $w_I = 1.3$ from $t_e$.
- **Experiment I axes:** The `budget` multiplier scales both cash and $B_i$ (affecting cash and perceived price cost jointly), whereas `w_price` alters only perceived price cost. Both axes write to `i_runs_budget.csv`, `i_runs_w_price.csv`, `i_summary.csv`, and `i_contrasts.csv`.

## Citation

Cite the preprint with its [Zenodo DOI](https://doi.org/10.5281/zenodo.25110098). For the simulation code, cite the GitHub repository and the commit you used. [`CITATION.cff`](CITATION.cff) contains metadata for both.

```bibtex
@misc{huynh2026hypecycle,
  author       = {Huynh, Kim-Hue},
  title        = {The Hype Cycle: Agent-Based Simulation of FOMO, Trend Diffusion, and Speculative Resale},
  year         = {2026},
  howpublished = {Zenodo preprint},
  doi          = {10.5281/zenodo.25110098},
  url          = {https://doi.org/10.5281/zenodo.25110098}
}
```

## License

- **Code:** Licensed under the [MIT License](LICENSE).
- **Manuscript & Figures:** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (if included in releases/repository).
