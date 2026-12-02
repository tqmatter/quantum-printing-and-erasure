# Dataset fields

The file `dataset_real.mat` contains the LLG simulation results used for
CNN training, validation, and testing.

Each column of `theta_all` represents one pulse. All per-sample fields
follow the same sample order, so each control vector has its corresponding
physical parameters and simulation results. Keep this dataset unchanged
when reproducing the reported training results.

## Sample fields

| Field | Meaning |
| --- | --- |
| `theta_all` | 18 x N matrix of adjustable interior envelope amplitudes, one pulse per column |
| `labels` | Binary writing label: 1 for success when 0.9 <= Q_mean_all <= 1.1, and 0 otherwise |
| `Q_mean_all` | Mean topological charge after the pulse, corresponding to Q_mean_last in simulate_one.m |
| `Q_std_all` | Standard deviation of the topological charge in the post-pulse observation interval |
| `Q_mean_window_all` | Mean topological charge during the final 5 ps of the pulse (15-20 ps) |
| `E_all` | Pulse energy U = E0^2 times the integral of A(t)^2 over the pulse duration, in (GV/m)^2 ps |
| `is_test` | Logical flag: 1 for test samples, 0 for samples available for training and validation |
| `timewindow_all` | Pulse duration of each sample, in ps |
| `beam_waist_all` | Beam waist of each sample, in mm |
| `frequency_all` | Optical frequency of each sample, in THz |
| `E_0_all` | Electric-field amplitude prefactor of each sample, in GV/m |

Here N is the total number of samples. The control amplitudes and the
topological charge are dimensionless. The two fixed zero-amplitude
endpoints are added when reconstructing an envelope from its controls.

The energy stored in `E_all` already contains the factor E0^2.
The success label is determined only by the post-pulse mean charge.
`Q_std_all` describes the variation of the post-pulse charge, while
`Q_mean_window_all` is a separate diagnostic used for waveform optimization.

## Simulation settings

The dataset also stores the settings used to generate the samples.

| Field | Meaning |
| --- | --- |
| `pc` | Pulse configuration |
| `energy_metric` | Energy definition, stored as E0^2_integral_A2 |
| `t_max` | Total simulation duration (ps) |
| `dt` | LLG integration time step (ps) |
| `save_interval` | Number of integration steps between regular saved snapshots |
| `grid_num` | Number of grid points along each spatial direction |
| `q_window_ps` | Duration of the final-pulse observation window (ps) |
| `N_samples` | Total number of samples |
| `N_train` | Number of non-test samples, before the training-validation split |
| `N_test` | Number of test samples |

## Reference dataset and data split

The dataset supplied with the paper contains:

| Quantity | Number of samples |
| --- | ---: |
| Total | 51,025 |
| Successful | 20,410 (40%) |
| Unsuccessful | 30,615 (60%) |
| Non-test samples | 43,174 |
| Training subset | 34,539 |
| Validation subset | 8,635 |
| Test subset | 7,851 |

The dataset stores which samples are reserved for testing in `is_test`.
When `surrogate_train.m` is run, the remaining samples are divided into
training and validation subsets, using approximately 20% of each class
for validation. The specific training, validation, and test indices are
saved in the trained model, together with the preprocessing parameters
and classification results.

Use the supplied `dataset_real.mat` and
`reference/surrogate_classifier.mat` together to reproduce the paper's
CNN performance figures.

## New simulation data

The optimization and Gaussian search scripts save their completed
LLG simulations in separate result files, including unsuccessful
waveforms. These files are not automatically appended to
`dataset_real.mat`. To use additional records for future training,
they must first be incorporated into a compatible working dataset.
