# Quantum Printing and Quantum Erasure: LLG Video Demonstration

MATLAB simulation of a two-dimensional ferromagnet driven by Laguerre-Gaussian optical pulses. The code solves the Landau-Lifshitz-Gilbert (LLG) equation and visualizes skyrmion writing, erasure, and the preparation of more complex magnetic textures.

Three-component magnetization is displayed using 3D arrows; the simulated magnetic layer is two-dimensional. The dashboard also shows optical magnetic fields, topological charge, and independent beam-strength indicators.

## Requirements

- MATLAB with Symbolic Math Toolbox (`laguerreL`).
- A working graphics environment for rendering and frame capture.
- MPEG-4 support for MATLAB's `VideoWriter`.
- No input dataset, Parallel Computing Toolbox, or GPU is required.

Development environment: **MATLAB R2025a on Windows 11**.

## Run

1. Download and extract the repository.
2. Open MATLAB and set `llg_demo` as the current folder.
3. Run:

```matlab
run_demo
```

The script clears the workspace and closes existing figures. It first calculates the magnetization dynamics, then renders the stored snapshots and writes a timestamped MP4 file into the current folder. Numerical arrays remain in the workspace; a MAT results file is not saved automatically.

## Default example and other magnetic textures

The default configuration demonstrates writing followed by erasure using two successive Gaussian pulses with opposite circular polarizations. It uses a 6 mm square domain, a 200 x 200 grid, a 0.01 ps integration step, and a 600 ps simulation window.

Edit `local_get_quick_config` in [run_demo.m](llg_demo/run_demo.m) to change the simulation settings. [Parameters](docs/PARAMETERS.md) provides definitions, units, and beam configurations for:

- Skyrmion writing and erasure.
- Skyrmionium through partial erasure.
- Skyrmionium using a single LG pulse.
- Nested textures through coherent beam superposition.

For simultaneous beams, set their envelope centers equal as described in the parameter guide; setting the sequential-pulse gap to zero is not sufficient.

## Storage and playback controls

- `dt` sets the time step for magnetization updates.
- `save_interval` sets the number of integration steps between regularly stored snapshots. The defaults give a spacing of 0.13 ps.
- `plot_stride` sets the spacing between displayed arrows in grid points. It does not change the simulation grid.
- `v_writer.FrameRate` sets video playback speed. It does not change the simulated dynamics or stored snapshots.

## Reference video and physical model

[View or download the writing-erasure reference video](videos/writing_erasure_reference.mp4). The recording includes the simulation configuration, magnetization evolution, and topological-charge history. Use its displayed settings when comparing results.

See [Reference results](docs/REFERENCE_RESULTS.md) for the recording description and [Model and units](docs/MODEL_AND_UNITS.md) for the magnetic dynamics, optical-field definitions, and topological-charge calculation.

## Citation

If you use this software in your research, please cite it using [CITATION.cff](CITATION.cff), which lists Xiang Li, Avinash Pathapati, Yuefei Liu, and Alexander V. Balatsky.

See [Changelog](CHANGELOG.md) for the release contents.
