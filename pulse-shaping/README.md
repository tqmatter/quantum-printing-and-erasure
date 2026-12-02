# CNN-assisted pulse shaping for skyrmion writing

This MATLAB package accompanies our study of machine-learning-assisted pulse shaping for quantum printing. A convolutional neural network (CNN) predicts whether a pulse produces a skyrmion, and direct Landau–Lifshitz–Gilbert (LLG) simulations verify the writing outcome. The aim is to identify successful waveforms with reduced pulse energy.

The package includes the curated simulation dataset, trained CNN, Gaussian reference results, and the code needed to reproduce the pulse-shaping figures.

## Requirements

- MATLAB R2025a (reference environment: Windows 11).
- Deep Learning Toolbox for CNN training and prediction.
- Symbolic Math Toolbox for the Laguerre–Gaussian field calculation (`laguerreL`).
- Parallel Computing Toolbox for dataset generation and optional parallel Gaussian searches.

CNN training uses the CPU. No GPU is required. Gaussian searches can also be performed serially.

## Getting started

1. Download or clone the repository.
2. Open MATLAB and set the repository folder as the current folder.
3. Run the scripts below as needed. The figures are displayed directly in MATLAB.

## Reproduce the paper figures

The supplied data and trained model allow the paper's pulse-shaping figures to be reproduced without retraining the CNN or performing new LLG simulations.

### Pulse parameterization

```matlab
plot_pulse_parameterization
```

This displays a representative pulse envelope, its adjustable control points, and the corresponding oscillating electric-field component.

### CNN performance

Run the following three scripts in the same MATLAB session:

```matlab
prepare_cnn_test_results
plot_cnn_confusion
plot_cnn_performance_bc
```

The first script evaluates the supplied CNN on the independent test set and prepares the data for the following two plots. The figures show the classification outcomes, recognition rates as functions of pulse energy, and CNN score distributions.

### Energy comparison with a Gaussian pulse

```matlab
plot_gaussian_comparison
```

This reconstructs the waveforms from the saved reference search and displays their envelopes and accumulated energies. The reference results are:

| Quantity | Value |
| --- | ---: |
| Lowest verified writing energy in the dataset | 745.47 (GV/m)^2 ps |
| Lowest successful sampled Gaussian energy | 1280.02 (GV/m)^2 ps |
| Energy reduction relative to the Gaussian reference | 41.76% |

## Retrain the CNN

```matlab
surrogate_train
```

The script trains a CNN using the supplied `dataset_real.mat`, which contains 51,025 labeled pulse waveforms. The training procedure uses a fixed random seed, CPU execution, and the test-set assignments stored in the dataset. The supplied reference results are:

| Quantity | Value |
| --- | ---: |
| Selected training epoch | 26 |
| Test samples | 7,851 |
| Overall test accuracy | 89.58% |
| Success recognition rate | 87.57% |
| Failure recognition rate | 90.94% |
| Precision of predicted successes | 86.69% |

The newly trained model is saved as `surrogate_classifier.mat` in the repository root. The supplied reference model, `reference/surrogate_classifier.mat`, is kept separately. The paper figures and optimization use the supplied model by default. To use a newly trained model instead, set the `model_file` variable in `prepare_cnn_test_results.m` and `optimize_pulse.m` to the newly saved file.

For reproducing the reported training results, keep the supplied dataset unchanged. Exact numerical agreement can depend on the MATLAB version and computing environment.

## Run new LLG simulations

### Simulate an individual pulse

For example, verify the successful low-energy waveform used in the Gaussian comparison:

```matlab
G = load('reference/gaussian_search.mat');
result = simulate_one(G.dataset_reference.theta, 'mode', 'fast');
disp(result.Q_mean_last)
disp(result.has_skyrmion)
```

A successful writing event has a post-pulse mean topological charge between 0.9 and 1.1, with `has_skyrmion = 1`. The default numerical settings match those used for the dataset in the paper. Use `'mode', 'full'` to also obtain the time evolution.

### CNN-assisted pulse optimization

```matlab
optimize_pulse
```

The script generates small changes to successful low-energy pulse shapes, screens candidates using a CNN score greater than 0.9, and verifies selected candidates by LLG simulation. The network remains fixed throughout the search. All completed real simulations, including failures, and the optimization log are saved in `results/optimization/`.

### Search for a Gaussian reference

```matlab
find_gaussian_amplitude_and_plot
```

This script verifies the lowest-energy successful dataset waveform and searches for the lowest successful sampled Gaussian amplitude under the same optical conditions. The Gaussian center and width are fixed. The search results and new simulation records are saved in `results/gaussian/`.

## Generate and curate a dataset

The supplied dataset already includes the samples used for the paper's CNN results. There is no need to regenerate it to reproduce the figures or retrain the reference classifier.

To generate additional simulation data:

```matlab
generate_data
```

This generates 5,000 new labeled waveforms by default, using random sampling and energy-focused sampling. To adjust the overall proportion of successful and unsuccessful samples to approximately 40:60:

```matlab
balance_dataset_4to6
```

**These scripts modify the working `dataset_real.mat`.** Run them in a separate copy of the repository if you wish to preserve the supplied reference dataset. New random sampling generates different waveforms from the original dataset.

## Main files

| File | Purpose |
| --- | --- |
| `dataset_real.mat` | LLG-labeled dataset used for CNN training and testing |
| `reference/surrogate_classifier.mat` | Trained classifier used for the paper |
| `reference/gaussian_search.mat` | Saved Gaussian search and lowest-energy dataset waveform |
| `pulse_config.m` | Pulse configuration |
| `generate_pulse.m`, `pchip_dlarray.m` | Pulse construction and interpolation |
| `simulate_one.m`, `check_skyrmion.m` | LLG simulation and writing-success criterion |

## Documentation

- [Parameters](docs/PARAMETERS.md)
- [Physical model and units](docs/MODEL_AND_UNITS.md)
- [Dataset fields](docs/DATASET_SCHEMA.md)
- [Reference results](docs/REFERENCE_RESULTS.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)

## Citation

If you use this software in your research, please cite the work using the information provided in [CITATION.cff](CITATION.cff).
