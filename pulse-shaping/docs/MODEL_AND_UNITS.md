# Model and units

## Magnetic dynamics

The magnetization is described by a three-component unit vector m = M/M_s
on a two-dimensional Cartesian mesh. Its dynamics follow the
Landau-Lifshitz-Gilbert (LLG) equation:

```text
dm/dt = -gamma/(1+alpha^2) * [m x B_eff + alpha*m x (m x B_eff)]
B_eff = c_ex*Laplacian(m) + B_opt + B_static + B_anisotropy
```

The anisotropy and static applied field are zero in this study. There is no
Dzyaloshinskii-Moriya interaction, dipolar field, or stochastic thermal
field. The exchange contribution is evaluated using a five-point
finite-difference stencil. Reflection of the neighboring grid values
at the outer boundaries implements homogeneous Neumann boundary conditions.
Each explicit Euler update is followed by local normalization of the
magnetization vector.

## Units

| Quantity | Unit |
| --- | --- |
| Coordinates and beam waist | mm |
| Time and pulse width | ps |
| Optical frequency | THz = ps^-1 |
| Electric-field amplitude prefactor | GV/m |
| Magnetic field | T |
| Exchange stiffness | J/m |
| Saturation magnetization | A/m |
| `gamma` | ps^-1 T^-1 |
| `c_ex` | T mm^2 |
| Unit magnetization and total charge | Dimensionless |
| Pulse energy measure | (GV/m)^2 ps |

`c_ex = (2*A_ex/M_s)*1e6` converts the exchange-field coefficient from
T m^2 to T mm^2, since spatial coordinates in the simulation are in
millimeters. Dividing an electric-field value in GV/m by the speed of
light in mm/ps gives the magnetic-field value in tesla directly.

## Pulse envelope and interpolation

Eighteen adjustable control amplitudes and two fixed zero-amplitude
endpoints define the pulse envelope. The control times and envelope
samples are uniformly spaced over the 20 ps pulse duration.

Pulse reconstruction uses piecewise cubic Hermite interpolation (PCHIP).
For a single control vector, `generate_pulse.m` calls `pchip_dlarray.m`.
For a matrix of control vectors, it uses MATLAB's
`interp1(...,'pchip')` separately for each column. CNN training reconstructs
the envelopes in batches, while individual LLG simulations use the
single-vector interpolation.

For LLG simulations, the reconstructed envelope is further interpolated
onto the integration time grid using PCHIP. The envelope is set to zero
outside the pulse duration, and negative interpolated values are clipped
to zero.

Before entering the CNN, successive groups of four envelope samples are
averaged, reducing the sequence length from 2000 to 500. A single mean and
standard deviation calculated from all training waveform values are used
to standardize every pulse. This preserves relative amplitude differences
between individual waveforms.

## Optical fields

At the focal plane with radial index p = 0, the dimensionless scalar
Laguerre-Gaussian (LG) mode and the corresponding complex spatial
electric-field amplitude are

```text
u_0l = sqrt(2/(pi*abs(l)!))*(sqrt(2)*rho/w0)^abs(l)
       *exp(-rho^2/w0^2)*exp(i*l*phi)
u_spatial = E0*u_0l
```

Here rho and phi are the transverse radial and azimuthal coordinates,
w0 is the beam waist, and l is the azimuthal index. There is no
additional factor of 1/w0 in the mode normalization.

The transverse components of the complex electric field are

```text
omega = 2*pi*freq
Ex_complex = u_spatial*A(t)*exp(-i*(omega*t+phi0_t))*cos(phi0_xy)
Ey_complex = u_spatial*A(t)*exp(-i*(omega*t+phi0_t))
             *exp(-i*s*pi/2)*sin(phi0_xy)
```

The physical electric field is the real part of the complex field.
The dataset uses n = 1, l = 0, s = +1, phi0_t = 0, and phi0_xy = pi/4.
The two transverse components therefore have equal amplitudes and a
relative phase of -s*pi/2, corresponding to circular polarization.

The transverse magnetic field is evaluated within the leading-order
paraxial approximation, applicable when the beam waist is sufficiently
large relative to the optical wavelength for the LG mode considered.
For propagation along the positive z direction,

```text
Bx = Re(-Ey_complex/c)
By = Re(Ex_complex/c)
```

The longitudinal magnetic field is calculated from the transverse
spatial derivatives of the complex electromagnetic vector potential:

```text
Ax_em = -i*Ex_complex/omega
Ay_em = -i*Ey_complex/omega
Bz = Re(dAy_em/dx - dAx_em/dy)
```

The approximation for the vector potential neglects corrections involving
temporal derivatives of the pulse envelope. The spatial derivatives are
evaluated by centered finite differences in the mesh interior and
one-sided x differences at the x boundaries. The longitudinal field is
set to zero at the outer y boundaries, including the corners, in
`simulate_one.m`.

The temporal electric-field component
`pulse.E_t = E0*A(t)*cos(omega*t)` is used for illustration, with the
fixed spatial and polarization factors omitted.

## Energy convention

For the fixed circular polarization and spatial mode, the pulse energy
measure used in the paper is

```text
U = E0^2 * integral(A(t)^2 dt), from t = 0 to T_pulse.
```

The two transverse components of a circularly polarized field oscillate
in quadrature. Their squared magnitudes add to a quantity proportional
to A(t)^2 because cos^2(omega*t) + sin^2(omega*t) = 1. The fixed spatial
and polarization factors are omitted from U.

`generate_pulse.m` evaluates the integral by summing the squared envelope
samples and multiplying by the sampling interval. It includes E0^2 in its
returned energy. The optimization objective, Gaussian comparison, and
accumulated-energy curves use trapezoidal integration.

## Topological charge and success

Each mesh cell is divided into two counterclockwise triangles,
`(00,10,11)` and `(00,11,01)`. For three unit magnetization vectors
a, b, c, the signed solid angle is calculated as

```text
Omega = 2*atan2(a dot (b x c), 1+a dot b+b dot c+c dot a)
q_cell = (Omega_triangle1+Omega_triangle2)/(4*pi)
Q = sum(q_cell over all cells)
```

The cell charge is already integrated over its spatial cell. Summing
these contributions gives the total topological charge Q without an
additional factor of cell area. The corresponding cell-average charge
density is `q_cell/(dx*dy)`.

Successful writing is defined by a post-pulse mean topological charge
in the closed interval [0.9, 1.1]. The function `check_skyrmion.m`
selects saved records labeled later than the pulse end for this
calculation. The separate quantity `Q_mean_window` is the mean charge
during the final 5 ps of the pulse (15-20 ps), and is used as a
diagnostic for waveform optimization.

In the simulator, the magnetization is updated before selected records
are stored under the step's beginning time. The recorded magnetization
therefore corresponds to a time one integration step later than its
stored time coordinate.

## CNN score

The sigmoid output of the CNN is a classification score in [0, 1].
A score approaching one indicates predicted successful writing. Because
training uses class weights and a curated class ratio, a score of 0.9
does not necessarily imply a 90% probability of successful writing.
Direct LLG simulations are used to verify selected optimization
candidates.
