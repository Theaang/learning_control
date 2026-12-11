# Learning to control established neural dynamics

Author: Thea Ng

## Setup

Use Python 3.12. Install the dependencies and start Jupyter from this directory.

```sh
python -m pip install -r requirements.txt
jupyter notebook
```

Each figure notebook runs its model and displays the assembled figure in the final cell.

## Notebooks

| Notebook | Analysis |
| --- | --- |
| [Figure 1](Figure_1.ipynb) | Familiar pretraining, novel object learning, recurrent and accumulator readouts, and half-gap crossings |
| [Figure 2](Figure_2.ipynb) | Fixed points, basin boundaries, and stochastic selection under matched inputs |
| [Figure 3](Figure_3.ipynb) | Two-cue regulator training, cue-aligned activity, factorial interventions, and the matched source-switch comparison |
| [Figure 4](Figure_4.ipynb) | Report windows, regulatory transfer, and the contributions of report and choice |
| [Figure 5](Figure_5.ipynb) | Evidence state landscapes, independent response function fits, and feedback to criterion |
| [Macaque](Macaque.ipynb) | Learning curves and held-out behavioral and neural forecasts |

## Code and data

[`models/`](models/) contains the training, simulation, and analysis code. [`data/`](data/) contains Perle’s trial-level behavioral and DMFC records, the empirical figure source tables, and aggregate forecast results.

### Refitting the macaque forecasts

`Macaque.ipynb` reads the included summaries by default. To rerun the cross-animal fits, set `MACAQUE_ANALYSIS_INPUTS` to the folder containing these prepared inputs:

- `forecast_trials.csv`
- `population_axes_100_150.csv`
- `forecast_policies.npz`, with keys `threshold` and `coordinated`

Preparing the trial and neural inputs requires access to the original unpublished recordings.
