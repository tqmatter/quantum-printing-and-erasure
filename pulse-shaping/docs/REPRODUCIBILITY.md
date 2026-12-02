# Reproducibility

## Supplied reference data

`dataset_real.mat` contains the 51,025 labeled LLG simulation
records used to train and evaluate the CNN reported in the paper.
The sample ordering and held-out test assignments should remain
unchanged when reproducing the reported training results.

`reference/surrogate_classifier.mat` contains the trained CNN,
and `reference/gaussian_search.mat` contains the saved Gaussian
search results and the corresponding lowest-energy successful
dataset waveform.

## Reproduce the figures

Run the following scripts from the repository root, in the order listed:

- `plot_pulse_parameterization` displays the representative
  pulse envelope and electric-field waveform.
- `prepare_cnn_test_results` evaluates the supplied CNN on
  the held-out test samples.
- `plot_cnn_confusion` displays the classification outcomes.
- `plot_cnn_performance_bc` displays the energy-dependent
  recognition rates and CNN score distributions.
- `plot_gaussian_comparison` compares the lowest-energy
  successful dataset waveform with the Gaussian reference.

These operations require neither CNN retraining nor new LLG
simulations.

## Retrain the CNN

Run `surrogate_train` to train the CNN using the supplied dataset.

The training procedure uses a fixed random seed, CPU execution,
and the stored test-set assignments. The newly trained model is
saved as `surrogate_classifier.mat` in the repository root,
without overwriting the supplied reference model.

The reference calculations use MATLAB R2025a on Windows 11.
Exact numerical agreement may depend on the MATLAB version,
Deep Learning Toolbox version, and computing environment.

## Generate new data and optimize pulses

`generate_data` produces new LLG simulation samples using
randomly generated pulse envelopes. Regenerating the dataset
is not required to reproduce the results reported in the paper.
Run this script in a separate copy of the repository to preserve
the supplied dataset.

`optimize_pulse` uses the trained CNN to identify promising
low-energy waveforms and verifies selected candidates through
direct LLG simulations. A new optimization run may identify
different successful waveforms.

`find_gaussian_amplitude_and_plot` searches for the lowest
successful sampled amplitude of the fixed Gaussian pulse shape.

Both searches use the pulse energy definition given in the
paper. Their results are saved separately from the supplied
reference files.
