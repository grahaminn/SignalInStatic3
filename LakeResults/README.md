# Saved results for the Slippery Lakes notebooks

Keep this folder next to the eight numbered notebooks in SignalInStatic3. Each notebook can run in a fresh kernel without opening the others. The combined [SlipperyLakes.ipynb](../SlipperyLakes.ipynb) contains all 24 experiments and runs training directly.

| Notebook | Experiments |
| --- | --- |
| [Training duration](../01_TrainingDuration.ipynb) | 1 |
| [Learning rates and uncertainty](../02_LearningRates.ipynb) | 2–7 |
| [Adaptive updates and Huber loss](../03_AdaptiveUpdates.ipynb) | 8–10 |
| [Double DQN, PPO and value estimates](../04_ValueEstimates.ipynb) | 11–14 |
| [Ensemble voting](../05_EnsembleVoting.ipynb) | 15–16 |
| [Poisson loss and controls](../06_PoissonLoss.ipynb) | 17–19 |
| [Hole penalties](../07_HolePenalties.ipynb) | 20–21, 24 |
| [Scaled cosh loss](../08_ScaledCosh.ipynb) | 22–23 |

Histories.zip contains the saved NumPy arrays used in the analyses. Predictions.zip holds the online and target Q-values for the checkpoint comparisons in notebook 04. HuberHoles.zip contains the penalty runs for Experiment 24. Cosh.zip contains both sets of runs for notebook 08. Leave all four files zipped. The arrays contain results, not trainable model weights.

To run new experiments, change use_saved_results to False in the first code cell and run the notebook from the top. This trains the comparison agents too, so it can take some time. Save a copy of the notebook first if you want to keep the previous outputs alongside your new ones. The archive files are read-only inputs.
