# Parameters

Edit `local_get_quick_config` in `llg_demo/run_demo.m` to change the physical, numerical, and beam settings. The tables below describe the supplied configuration and the beam parameters used to generate different magnetic textures. Editing this document does not change the simulation settings.

## Magnetic system and numerical settings

| Setting | Value | Meaning |
| --- | --- | --- |
| `x_range`, `y_range` | `[-3, 3]` mm | Square simulation domain, 6 mm along each direction |
| `grid_num` | 200 | Grid points per direction, including endpoints; 200 x 200 points in total |
| Grid spacing | `6/199` mm | Approximately 30.15 micrometers along each direction |
| `t_start` | 0 ps | Start of integration |
| `t_max` | 600 ps | End of integration |
| `dt` | 0.01 ps | Time step for magnetization updates |
| `alpha` | 0.25 | Gilbert damping constant |
| `gamma` | 0.176 ps^-1 T^-1 | Positive magnitude of the gyromagnetic ratio |
| `A_ex` | 2.1e-11 J/m | Exchange stiffness |
| `Ms` | 1.7e6 A/m | Saturation magnetization |
| `c_ex` | `2*A_ex/Ms*1e6` T mm^2 | Exchange-field coefficient for spatial coordinates in mm |
| `c_ani` | 0 T | Uniaxial anisotropy field coefficient; zero disables this contribution |
| `uhat` | `[0, 0, 1]` | Unit vector along the optional anisotropy axis |
| `B_ext_magnitude` | 0 T | Static external magnetic-field magnitude; zero disables this contribution |
| `B_ext_direction` | `[0, 0, 1]` | Unit vector specifying the static field direction |

`M_current` stores the dimensionless unit magnetization. Initially, all magnetization vectors point along negative z (`m_z = -1`). The exchange calculation assumes equal grid spacings along x and y.

`A_ex` and `Ms` are entered in SI units. Their combination `2*A_ex/Ms` has units of T m^2. Multiplication by `1e6` converts it to T mm^2, matching the spatial derivatives calculated using distances in mm.

## Optical parameter definitions

The suffix `_1` or `_2` identifies the beam. For example, `E0_1` sets the field scale of Beam 1, and `l_2` sets the azimuthal index of Beam 2.

| Parameter | Meaning | Unit or convention |
| --- | --- | --- |
| `freq` | Optical frequency | THz, equivalent to ps^-1 |
| `E0` | Electric-field scale multiplying the dimensionless LG mode | GV/m; not the actual spatial peak field |
| `w0` | Beam waist | mm |
| `p` | Laguerre-Gaussian radial index | Nonnegative integer |
| `l` | Laguerre-Gaussian azimuthal index | Integer; specifies the azimuthal phase winding |
| `s` | Circular-polarization sign | +1 or -1, with the convention defined in the model notes |
| `phi0_t` | Constant temporal phase offset | Radians |
| `phi0_xy` | Angle determining the relative x/y electric-field amplitudes | `pi/4` gives equal amplitudes and circular polarization |
| `t_Gauss_center` | Gaussian envelope center | ps |
| `t_Gauss_width` | Gaussian envelope width parameter | ps; envelope is `exp(-(t-tc)^2/tau^2)` at `z0 = 0` |
| `n` | Refractive-index parameter | Set to 1 for the configurations documented here |

The following settings are shared by both beams:

| Setting | Value | Meaning |
| --- | --- | --- |
| `xc`, `yc` | 0 mm | Beam-axis position in the magnetic layer |
| `z0` | 0 mm | Focal-plane offset; zero places the layer at the beam waist |
| `c` | 0.3 mm/ps | Speed of light in the simulation units |
| `time_evolute` | `true` | Include the optical oscillation in time |

The beam structures `opt1` and `opt2` set `GaussPulseSet = true`, selecting Gaussian temporal envelopes. Setting a beam's `E0` to zero disables its applied field.

## Default configuration: writing followed by erasure

The supplied script applies two successive Gaussian pulses with opposite circular polarizations.

| Parameter | Beam 1 | Beam 2 |
| --- | --- | --- |
| `freq` | 0.5 THz | 0.5 THz |
| `E0` | 5 GV/m | 5 GV/m |
| `w0` | 1 mm | 1 mm |
| `p` | 0 | 0 |
| `l` | 0 | 0 |
| `s` | +1 | -1 |
| `phi0_t` | 0 | 0 |
| `phi0_xy` | `pi/4` | `pi/4` |
| `t_Gauss_center` | 80 ps | 293.5 ps |
| `t_Gauss_width` | 35 ps | 35 ps |
| `n` | 1 | 1 |

Beam 2's center is calculated by:

```matlab
t_end_1 = cfg.t_Gauss_center_1 + 3 * cfg.t_Gauss_width_1;
gap = 0.1 * cfg.t_Gauss_width_1;
cfg.t_Gauss_center_2 = ...
    t_end_1 + gap + 3 * cfg.t_Gauss_width_2;
```

This separates the nominal pulse intervals extending three width parameters on either side of each center. Gaussian tails are not truncated, so the pulses do not have exact finite temporal support.

## Beam configurations for different magnetic textures

The following examples use the same simulation code. Change the beam settings in `local_get_quick_config`; the LLG solver does not need to be changed.

Unless specified below, retain the default numerical and magnetic settings, `freq = 0.5` THz, `p = 0`, `n = 1`, `phi0_t = 0`, `phi0_xy = pi/4`, and Gaussian width parameters of 35 ps for both beams. Each example starts from the uniform `m_z = -1` state.

### Skyrmionium through partial erasure

Use a writing pulse followed by a narrower pulse with opposite circular polarization:

| Parameter | Beam 1 | Beam 2 |
| --- | --- | --- |
| `E0` | 10 GV/m | 5 GV/m |
| `w0` | 1 mm | 0.3 mm |
| `l` | 0 | 0 |
| `s` | +1 | -1 |

Keep the sequential timing formula above. The pulse centers remain 80 ps and 293.5 ps with the default widths. The narrower second pulse acts on the central region of the texture created by the first pulse.

### Skyrmionium using a single LG pulse

Set Beam 1 to:

| Setting | Value |
| --- | --- |
| `E0_1` | 9 GV/m |
| `w0_1` | 1 mm |
| `l_1` | -1 |
| `s_1` | +1 |

Disable Beam 2:

```matlab
cfg.E0_2 = 0;
```

Keep Beam 1's envelope center at 80 ps and its width parameter at 35 ps. Beam 2's remaining parameters do not affect the applied field when its amplitude is zero.

### Nested textures through coherent beam superposition

Apply a Gaussian beam (`l_1 = 0`) and an LG beam simultaneously. Both have `s = +1`. Choose the remaining beam parameters from the table:

| `l_2` | `E0_1` (GV/m) | `w0_1` (mm) | `E0_2` (GV/m) | `w0_2` (mm) |
| --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 8 | 1.4 |
| 2 | 12 | 0.9 | 12 | 1 |
| 3 | 12 | 0.9 | 12 | 1 |
| 4 | 13 | 1.1 | 13 | 1 |

For all four cases, use:

```matlab
cfg.l_1 = 0;
cfg.s_1 = 1;
cfg.s_2 = 1;
```

Replace the sequential Beam 2 center-time assignment with:

```matlab
% Apply both beams simultaneously.
cfg.t_Gauss_center_2 = cfg.t_Gauss_center_1;
```

This gives both pulses the same center, 80 ps. Keep both width parameters at 35 ps and both temporal phases at zero. Ensure that no later assignment overwrites this center time.

Setting only `gap = 0` does not make the pulses simultaneous: the sequential formula still separates their centers by three widths from each pulse.

These configurations generate the nested textures before any subsequent erasing pulse is applied.

## Snapshot storage and visualization

| Setting | Value | Meaning |
| --- | --- | --- |
| `save_interval` | 13 | Integration steps between regularly stored snapshots; 0.13 ps with the default `dt` |
| `plot_stride` | 10 | Display one magnetization arrow every ten grid points along each direction |
| `v_writer.FrameRate` | 60 | Video playback frames per second |
| `v_writer.Quality` | 100 | Video encoding quality setting |
| `n_rbins` | 100 | Radial intervals used for the accumulated topological charge |

`save_interval` and `plot_stride` are set in `local_get_quick_config`. `n_rbins` is defined in the radial-bin section of the main script. Video settings are defined where `VideoWriter` is initialized.

Changing `save_interval` changes storage frequency, while changing `plot_stride` changes displayed arrow density. Neither changes the magnetization integration step or the simulation grid. `FrameRate` changes playback speed only.
