# Learning to control established neural dynamics
Thea Ng

Use Python 3.12. Install the dependencies with python -m pip install -r requirements.txt, then run the notebooks from this directory. Each figure notebook starts from the model and displays the assembled figure in its final cell.

Figure_1.ipynb: Familiar pre-training, novel object learning, recurrent and accumulator readouts, and half-gap crossings
Figure_2.ipynb: Fixed points, basin boundaries, and stochastic selection under matched inputs
Figure_3.ipynb: Two-cue regulator training, cue-aligned rates, factorial interventions, and the matched source-switch comparison
Figure_4.ipynb: Report windows, regulatory transfer, and the contributions of report and choice
Figure_5.ipynb: Evidence state landscapes, independent response function fits, and feedback to criterion
Macaque.ipynb: Learning curves and the held-out behavioral and neural summaries

The `models` directory contains the training, simulation, and analysis functions. The data directory contains Perle's analysis-ready trial and DMFC records, the empirical figure source tables, and aggregate forecast results. The aggregate results are sufficient to reproduce the reported comparisons. Refitting the cross-animal forecasts requires the original recordings that are still unpublished. The macaque notebook reads the included summary tables by default. To rerun the fits, point MACAQUE_ANALYSIS_INPUTS to the folder with forecast_trials.csv, population_axes_100_150.csv, and forecast_policies.npz (keys threshold and coordinated).