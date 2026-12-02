# Parameters

## Pulse configuration

The pulse parameters are defined in `pulse_config.m`. The values below are used in the pulse-shaping calculations.

| Variable | Value | Meaning |
| --- | --- | --- |
| `E0` | 20 GV/m | Electric-field amplitude prefactor multiplying the dimensionless LG mode and temporal envelope |
| `f_c` | 0.5 THz | Optical frequency |
| `T_pulse` | 20 ps | Pulse duration, corresponding to ten optical cycles |
| `Nt_pulse` | 2000 | Number of uniformly spaced envelope samples, including both endpoints |
| `K` | 20 | Total number of uniformly spaced control points |
| `n_free` | 18 | Number of adjustable interior control amplitudes |

The first and last control amplitudes are fixed to zero, and the adjustable amplitudes lie in [0, 1]. The envelope is constructed using piecewise cubic Hermite interpolation (PCHIP).

The pulse-shaping energy measure is

```text
U = E0^2 * integral(A(t)^2 dt), from t = 0 to T_pulse.
```

Its unit is (GV/m)^2 ps. The fixed spatial and polarization factors are omitted. This definition includes both transverse components of the circularly polarized field, up to those fixed factors.

## Optical and magnetic simulation

### Optical field

The optical mode and beam parameters are fixed for the writing problem considered here.

| Parameter | Value |
| --- | --- |
| Beam waist w0 | 1 mm |
| LG radial index p | 0 |
| LG azimuthal index l | 0 |
| Circular polarization s | +1 |
| Refractive index n | 1 |
| Initial temporal phase | 0 |
| Polarization amplitude angle | pi/4 (equal transverse component amplitudes) |
| Beam center and focal plane | x = y = z = 0 mm |
| Speed of light c | 0.3 mm/ps |

### Magnetic parameters

| Parameter | Symbol | Value |
| --- | --- | --- |
| Exchange stiffness | A_ex | 2.1e-11 J/m |
| Saturation magnetization | M_s | 1.7e6 A/m |
| Gilbert damping constant | alpha | 0.25 |
| Gyromagnetic-ratio magnitude | gamma | 0.176 ps^-1 T^-1 |

The initial magnetization is uniform along the negative z direction. The effective field includes exchange and the optical magnetic field. Magnetic anisotropy and the static applied field are zero.

### Numerical settings

The following are the default settings in `simulate_one.m` and the settings used by `generate_data.m`. The optimization and Gaussian search scripts read the simulation settings from the dataset.

| Setting | Value |
| --- | --- |
| Spatial domain | [-2.5, 2.5] mm along both x and y |
| Grid | 120 x 120 points, including endpoints |
| Grid spacing | 5/119 mm (approximately 42.02 micrometers) |
| Simulation duration | 22 ps |
| Integration time step | 0.002 ps |
| Snapshot interval | 10 integration steps (0.02 ps between regular snapshots) |
| Final-pulse observation window | 15-20 ps, including the endpoints if recorded |
| Post-pulse observation window | All saved records labeled later than 20 ps |
| Successful writing criterion | Post-pulse mean topological charge in [0.9, 1.1] |

These are the numerical settings used for the machine-learning dataset in the paper. Magnetization evolves at every integration step, regardless of how frequently snapshots are stored. Full mode returns the spatial and temporal histories; fast mode returns the charge summaries and writing outcome without storing those large histories.

## Dataset generation and curation

The settings in `generate_data.m` control the generation of additional simulation-labeled pulses.

| Setting | Value |
| --- | --- |
| New samples per run | 5000 |
| Initial random sampling | 50% |
| Energy-focused sampling | 50% |
| Focused target energy range | 0.80 to 1.20 times the reference energy |
| New test-set fraction | 20% |
| Simulation batch size | 40 |
| Random number generator | `rng('shuffle')` |

The reference energy is the lowest successful energy found in the initial random sampling stage. If no success is found, the lowest successful energy under the same optical conditions in the existing dataset is used. The upper target energy is limited by the pulse with all adjustable amplitudes equal to one.

`balance_dataset_4to6.m` retains all successful samples and randomly selects a subset of failed samples to obtain approximately 40% successes and 60% failures in the overall dataset. It uses the fixed random seed `20261026`.

## CNN architecture

The architecture is defined in `surrogate_train.m`.

| Stage | Setting |
| --- | --- |
| Waveform input | 500 envelope samples |
| First convolution | 8 filters, length 7, followed by ReLU and pooling |
| Second convolution | 16 filters, length 5, followed by ReLU and pooling |
| Third convolution | 32 filters, length 3, followed by ReLU |
| Flattened waveform features | 32 x 125 = 4000 values |
| Waveform branch output | 32 values |
| Scalar branch input | 5 scalars; only pulse energy varies in this study |
| Scalar branch output | 16 values |
| Combined input | 48 values |
| Combined hidden layer | 32 values, followed by ReLU |
| Dropout probability | 0.25 during training |
| Output | One success score obtained from the sigmoid of the final logit |

The scalar inputs are pulse duration, beam waist, optical frequency, electric-field amplitude prefactor, and pulse energy. The first four remain constant in the dataset used in the paper.

## CNN training

The training settings are defined at the beginning of `surrogate_train.m`.

| Setting | Value |
| --- | --- |
| Random number generator | `rng(20261026, 'twister')` |
| Execution device | CPU |
| Maximum epochs | 100 |
| Batch size | 64 |
| Initial learning rate | 1e-3 |
| Minimum learning rate | 1e-5 |
| L2 regularization coefficient | 1e-4 |
| Training-energy intervals | Up to 8 intervals with approximately equal numbers of training samples |
| Maximum class weight before normalization | 20 |
| Validation fraction of each non-test class | Approximately 20% |
| Waveform averaging factor | 4 (2000 samples become 500) |
| Classification threshold | 0.5 |
| Early stopping | At least 15 epochs; stop after 12 consecutive epochs without improvement |

The CNN is trained using weighted binary cross-entropy, with an L2 penalty on the network weights. Adam updates the network parameters. The learning rate is halved after every six consecutive epochs without an improvement in the validation score, down to the minimum learning rate.

The validation score is the minimum of three measures: successful-pulse recognition, unsuccessful-pulse recognition, and precision of predicted successes. The model with the highest validation score is retained. The test data are excluded from training and model selection.

## Waveform optimization

The search settings are defined in `optimize_pulse.m`.

| Setting | Value |
| --- | --- |
| CNN candidate-selection threshold | p > 0.90 |
| Starting-waveform charge criterion | Q_mean_window > 0.10 |
| Energy limit for starting and candidate waveforms | 1.01 times the lowest verified successful energy found so far |
| Starting waveforms per round | At most 30 |
| Candidate proposals per starting waveform | 80 |
| LLG simulations per round | At most 40 |
| Maximum search rounds | 20 |
| Initial perturbation standard deviation | 0.020 |
| Minimum perturbation standard deviation | 0.003 |
| Perturbation reduction factor | 0.80 |
| Stop after consecutive rounds without sufficient improvement | 4 rounds |
| Minimum fractional energy improvement | 1e-4 (0.01%) |
| Minimum separation between candidate control vectors | 0.025, measured by Euclidean distance in the control space |
| Random number generator | `rng(20261028, 'twister')` |

The starting waveforms must be verified successes from non-test data under the same optical conditions. Each candidate must reduce the energy of its starting waveform and satisfy the energy limit. The lowest-energy candidates above the CNN threshold are selected for direct LLG simulations.

`Q_mean_window` is the simulated mean topological charge during the final part of the pulse. It is used as a guide for selecting successful waveforms with potential for further energy reduction. The final writing outcome is always determined from the post-pulse mean charge.

The perturbation size decreases when a round produces no sufficient improvement and returns to its initial value when sufficient improvement is found.

## Gaussian reference

The reference Gaussian is constructed on the same control-point grid using

```text
g(t) = exp(-0.5 * ((t - tc)/sigma)^2).
```

| Setting | Value |
| --- | --- |
| Gaussian center tc | T_pulse/2 = 10 ps |
| Gaussian standard deviation sigma | T_pulse/6 (approximately 3.333 ps) |
| Initial amplitude increment | 0.02 |
| Refinement factor | 10 |
| Refinement rounds | 3 |
| Final amplitude increment | 0.00002 |
| Parallel workers requested | 8 |
| Maximum simulation batch size | 8 |

The Gaussian value at the first endpoint is subtracted from the control amplitudes, negative values are clipped to zero, and both endpoints are fixed to zero. The control profile is normalized to a maximum of one before scaling its amplitude.

`find_gaussian_amplitude_and_plot.m` starts an amplitude search at 0.02, increasing it in steps of 0.02 up to one. After a successful amplitude is found, further batches exclude amplitudes above the lowest known success. The interval immediately below that success is then refined three times. Only the amplitude is varied; the Gaussian center and width remain fixed. The lowest successful sampled amplitude defines the Gaussian reference.
