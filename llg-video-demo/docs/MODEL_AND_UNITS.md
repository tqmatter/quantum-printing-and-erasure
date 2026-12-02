# Model and units

## Magnetic dynamics

The unit magnetization m(x,y,t) has three components and evolves on a 2D mesh:

```text
dm/dt = -gamma/(1 + alpha^2)
        * [m x B_eff + alpha * m x (m x B_eff)].
B_eff = c_ex * Laplacian(m) + B_opt + B_static + B_anisotropy.
```

Default anisotropy and static field are zero. There is no Dzyaloshinskii-Moriya
interaction, dipolar field, or stochastic thermal field. Exchange uses a
five-point stencil with reflected boundary values (homogeneous Neumann
conditions). Explicit Euler integration is followed by local normalization.
Scientific conclusions require convergence checks for the chosen regime.

## Units

| Quantity | Unit |
| --- | --- |
| Coordinates / waist | mm |
| Time / pulse width | ps |
| Frequency | THz = ps^-1 |
| Electric field scale | GV/m |
| Magnetic field | T |
| `gamma` | ps^-1 T^-1 |
| `c_ex` | T mm^2 |
| Unit magnetization / total charge | Dimensionless |

`c_ex = (2*A_ex/Ms)*1e6` converts T m^2 to T mm^2. In this combined unit
system, dividing electric-field numbers in GV/m by `c = 0.3` mm/ps gives
magnetic-field numbers in tesla.

## Optical fields

At z=0 and p=0, the spatial factor including E0 is

```text
u = E0 * sqrt(2/(pi*abs(l)!)) * (sqrt(2)*rho/w0)^abs(l)
    * exp(-rho^2/w0^2) * exp(i*l*phi).
Ex_complex = u*A(t)*exp(-i*(omega*t + phi0_t))*cos(phi0_xy).
Ey_complex = u*A(t)*exp(-i*(omega*t + phi0_t))
             *exp(-i*s*pi/2)*sin(phi0_xy).
omega = 2*pi*freq;  A(t) = exp(-(t-tc)^2/tau^2).
```

There is no extra division by w0. E0 is not a normalization that keeps
spatially integrated power fixed as waist changes. At the default amplitude
ratio, `Ey_complex/Ex_complex = -i*s`; this defines the polarization convention.

The code uses `Bx = Re(-Ey_complex/c)` and `By = Re(Ex_complex/c)`.
The longitudinal field is `Bz = Re(dAy/dx - dAx/dy)`, with
`A_complex = -i*E_complex/omega`. These are prescribed paraxial,
frequency-domain field approximations; envelope-time-derivative corrections
are omitted. Beams are added coherently at the magnetic-field level.
Only n=1 and focal-plane operation are covered by this example.

## Topological quantities

Each cell is split into triangles `(00,10,11)` and `(00,11,01)`. For the
ordered unit vectors a,b,c, the signed spherical area is

```text
Omega = 2*atan2(a dot (b x c), 1 + a dot b + b dot c + c dot a).
q_cell = (Omega_triangle1 + Omega_triangle2)/(4*pi).
Q = sum(q_cell over all cells).
```

`saved_skDens` stores q_cell, an integrated cell charge. A cell-average
charge density would be `q_cell/(dx*dy)`; do not multiply q_cell by area
again when computing Q.

Radial bins use each cell's lower-left node as its location. This is a
finite-resolution approximation. Beyond the inscribed-circle radius
(3 mm here), the circular region is truncated by the square domain.

## Displayed beam strength and arrow styling

`I1_history` and `I2_history` are independent indicators
`A_j(t)^2*sum(abs(u_j)^2)*dx*dy`, in (GV/m)^2 mm^2. They are not SI
intensities in W/m^2 and omit coherent cross terms. For the default
circular polarization, the integral of squared real electric-field
magnitude of a single beam is half this indicator.

Arrow scale, transparency, lighting, halos, and drawing stride affect
visualization only; they do not modify the simulated magnetization.
