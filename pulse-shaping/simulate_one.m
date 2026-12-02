%% simulate_one.m
% Simulate the magnetization dynamics driven by a single optical pulse
% using the Landau-Lifshitz-Gilbert (LLG) equation.
%
% The physical model and numerical methods are the same as those
% used in the companion LLG demonstration code for quantum printing
% and quantum erasure, with simulation parameters chosen for
% machine-learning dataset generation.
%
% Position is in mm, time in ps, electric-field amplitude in GV/m,
% and magnetic field in T.
%
% The initial magnetization is uniform along the negative z direction.
% Homogeneous Neumann boundary conditions are imposed on the magnetization.
% Time integration uses the explicit Euler method, followed by normalization
% of the local magnetization vectors.
%
% Fast mode returns only the quantities needed for dataset generation,
% including the writing outcome and the mean topological charges.
% Full mode additionally returns the time evolution of the magnetization,
% optical magnetic field, and topological charge.
%
% Q_mean_last is the mean topological charge after the pulse.
% Q_mean_window is the mean topological charge during the final part
% of the pulse.

function result = simulate_one(theta, varargin)

%% 1. Simulation parameters

% The input theta contains the adjustable envelope amplitudes.
% The pulse configuration fixes the electric-field amplitude prefactor,
% optical frequency, pulse duration, and number of control points.
pc = pulse_config();

% Default simulation settings used for dataset generation in this study.
% The simulation continues for 10% of the pulse duration after the pulse
% has ended, allowing the post-pulse magnetic response to be evaluated.
default_t_max = pc.T_pulse * 1.1;

% Duration of the final-pulse window used to calculate Q_mean_window.
default_q_window_ps = pc.T_pulse / 4;

% The default parameters reproduce the dataset simulation conditions
% used in this study. Optional inputs allow users to specify different
% simulation settings when needed.
p = inputParser;

addParameter(p, 'mode', 'full');
addParameter(p, 't_max', default_t_max);
addParameter(p, 'dt', 0.002);
addParameter(p, 'save_interval', 10);
addParameter(p, 'grid_num', 120);
addParameter(p, 'q_window_ps', default_q_window_ps);
addParameter(p, 'beam_waist', 1.0);
addParameter(p, 'verbose', false);

parse(p, varargin{:});

mode          = p.Results.mode;          % Output mode: full or fast
t_max         = p.Results.t_max;         % Total simulation time (ps)
dt            = p.Results.dt;            % Integration time step (ps)
save_interval = p.Results.save_interval; % Steps between stored snapshots
grid_num      = p.Results.grid_num;      % Grid points along each direction
q_window_ps   = p.Results.q_window_ps;   % Final-pulse observation window (ps)
beam_waist    = p.Results.beam_waist;    % LG beam waist (mm)
verbose       = p.Results.verbose;       % Display simulation progress

% The simulation must extend beyond the pulse duration
% to evaluate whether a skyrmion remains after the optical field is removed.
% The final-pulse observation window must lie within the pulse duration.

if ~isscalar(q_window_ps) || ~isfinite(q_window_ps) || q_window_ps <= 0
    error('q_window_ps must be a positive finite scalar in ps.');
end

if q_window_ps > pc.T_pulse
    error('q_window_ps cannot exceed the pulse duration.');
end

if t_max <= pc.T_pulse
    error('t_max must exceed the pulse duration.');
end

if ~isscalar(beam_waist) || ~isfinite(beam_waist) || beam_waist <= 0
    error('beam_waist must be a positive finite scalar in mm.');
end

% Determine whether the full magnetization and field histories
% should be stored.
is_full = strcmp(mode, 'full');


%% 2. Construct the pulse envelope

E0       = pc.E0;
f_c      = pc.f_c;
T_pulse  = pc.T_pulse;
Nt_pulse = pc.Nt_pulse;
K        = pc.K;

% Construct the pulse envelope from the adjustable control amplitudes.
pulse = generate_pulse(theta, ...
    'f_c', f_c, ...
    'T', T_pulse, ...
    'Nt', Nt_pulse, ...
    'K', K);

% Extract the pulse envelope A(t) and convert its amplitudes
% to double precision for the LLG simulation.
A_pulse = to_double_local(pulse.A_t);

% Extract the time coordinates corresponding to these amplitudes (ps).
t_pulse = pulse.t;

%% 3. Construct the spatial mesh

% The magnetic film occupies a square of side length 5 mm
% in the focal plane of the incident optical beam.
x_range = [-2.5, 2.5];
y_range = [-2.5, 2.5];

% Construct a uniformly spaced Cartesian mesh.
x_vec = linspace(x_range(1), x_range(2), grid_num);
y_vec = linspace(y_range(1), y_range(2), grid_num);

[xv, yv] = meshgrid(x_vec, y_vec);

% Transpose the coordinate arrays so that the first array index
% corresponds to the x direction and the second to the y direction.
xv = xv';
yv = yv';

% The magnetic layer lies in the focal plane z = 0.
zv = zeros(size(xv));

% Spatial intervals between adjacent mesh points (mm).
dx = abs(xv(2,1) - xv(1,1));
dy = abs(yv(1,2) - yv(1,1));

[Nx, Ny] = size(xv);


%% 4. Initial magnetization

% Each mesh point contains a three-component unit magnetization vector.
% Initialize every vector along the negative z direction.
%
% m_x = 0, m_y = 0, m_z = -1.

M_current = zeros(Nx, Ny, 3);
M_current(:,:,3) = -1.0;


%% 5. Construct the simulation time grid

t_start = 0;

% Determine the total number of LLG integration steps.
time_steps = round((t_max - t_start) / dt);

% Estimate the number of stored snapshots.
% Magnetization dynamics are integrated at every time step,
% while snapshots are stored only at selected steps.
total_saved_frames = floor(time_steps / save_interval) + 1;

% Time at the beginning of each integration step.
t_sim = t_start + (0:time_steps-1) * dt;

% The pulse envelope and the LLG solver use different time grids.
% Interpolate the envelope onto the LLG integration times.
% Set the envelope to zero outside the pulse window.
A_env = interp1(t_pulse, A_pulse, t_sim, 'pchip', 0);

% Ensure that the envelope amplitude remains nonnegative.
A_env = max(A_env, 0);


%% 6. Optical and magnetic parameters

% The writing beam has radial index p = 0, orbital angular momentum
% index l = 0, and circular polarization s = +1.
%
% phi0_xy = pi/4 gives equal amplitudes for the two transverse
% electric-field components.
% phi0_t specifies the initial temporal phase.
% c is the speed of light in mm/ps.
% n is the refractive index.

opt = struct( ...
    'freq', f_c, ...
    'E0', E0, ...
    'w0', beam_waist, ...
    'n', 1.0, ...
    'phi0_t', 0.0, ...
    'phi0_xy', pi/4, ...
    'p', 0, ...
    'l', 0, ...
    's', 1, ...
    'c', 0.3, ...
    'time_evolute', true);

% Magnetic parameters.
A_ex = 2.1e-11; % Exchange stiffness (J/m)
M_s  = 1.7e6;   % Saturation magnetization (A/m)

% Exchange-field coefficient:
%
% B_ex = (2*A_ex/M_s) * Laplacian(m).
%
% The factor 1e6 converts the coefficient from T*m^2 to T*mm^2,
% since spatial coordinates in the simulation are expressed in mm.
c_ex = 2 * A_ex / M_s * 1e6;

% Magnitude of the gyromagnetic ratio in rad/(ps*T).
gamma = 0.176;

% Collect the simulation parameters.
% The present study includes exchange interactions and Zeeman coupling
% to the optical magnetic field.
% Optional anisotropy and static magnetic fields are set to zero.

cfg = struct( ...
    'x_range', x_range, ...
    'y_range', y_range, ...
    'grid_num', grid_num, ...
    't_start', t_start, ...
    't_max', t_max, ...
    'dt', dt, ...
    'save_interval', save_interval, ...
    'alpha', 0.25, ...
    'gamma', gamma, ...
    'A_ex', A_ex, ...
    'M_s', M_s, ...
    'c_ex', c_ex, ...
    'c_ani', 0.0, ...
    'uhat', [0,0,1], ...
    'B_ext_magnitude', 0.0, ...
    'B_ext_direction', [0,0,1], ...
    'xc', 0, ...
    'yc', 0, ...
    'z0', 0, ...
    'c', 0.3);


%% 7. Precompute the spatial optical fields

% The spatial dependence of the optical field is fixed throughout
% the simulation. Calculate it once and subsequently multiply it
% by the time-dependent envelope and oscillating phase.
[u_spatial, w_angular] = local_precompute_LG_spatial( ...
    xv, yv, zv, cfg, opt);

% Construct the spatially uniform static magnetic field, if present.
% Its magnitude is zero in this study.
B_ext_const = reshape( ...
    cfg.B_ext_magnitude * cfg.B_ext_direction, [1,1,3]);

% Polarization amplitudes along the x and y directions.
pol_m_x = cos(opt.phi0_xy);
pol_m_y = sin(opt.phi0_xy);

% Relative phase between the two transverse electric-field components.
s_pol = exp(-1j * opt.s * pi / 2);

% Construct the complex spatial electric-field components.
u_sp_x = u_spatial * pol_m_x;
u_sp_y = u_spatial * (s_pol * pol_m_y);

% For optical propagation along the positive z direction,
% the leading-order paraxial approximation gives
%
% Bx = -Ey/c,
% By =  Ex/c.

By_c =  u_sp_x / opt.c;
Bx_c = -u_sp_y / opt.c;

% Construct the complex vector potential using
%
% A = -i * E / omega.
%
% Here Ax_c and Ay_c denote components of the electromagnetic
% vector potential, not the dimensionless pulse envelope A(t).

Ax_c = -1j / w_angular * u_sp_x;
Ay_c = -1j / w_angular * u_sp_y;

% Calculate the longitudinal magnetic-field component from
% the transverse spatial derivatives of the vector potential.
%
% Bz = dAy/dx - dAx/dy.

Bz_c = local_precompute_Bz_from_A(Ax_c, Ay_c, dx, dy);

% Separate the real and imaginary parts of the complex spatial fields.
% This allows the time-dependent physical magnetic field to be
% calculated efficiently during each integration step.
Bx_re = real(Bx_c);
Bx_im = imag(Bx_c);

By_re = real(By_c);
By_im = imag(By_c);

Bz_re = real(Bz_c);
Bz_im = imag(Bz_c);


%% 8. Allocate storage for simulation results

% Full mode stores the spatial magnetization and optical magnetic
% field at every saved time.
% Fast mode avoids storing these large arrays, but still records
% the topological charge internally to determine the writing outcome.

if is_full

    saved_M  = zeros(Nx, Ny, 3, total_saved_frames);

    saved_Bx = zeros(Nx, Ny, total_saved_frames);
    saved_By = zeros(Nx, Ny, total_saved_frames);
    saved_Bz = zeros(Nx, Ny, total_saved_frames);

    I_history = zeros(1, total_saved_frames);

else

    saved_M  = [];

    saved_Bx = [];
    saved_By = [];
    saved_Bz = [];

    I_history = [];

end

% Record the time and total topological charge of each saved snapshot.
t_history = zeros(1, total_saved_frames);
Q_history = zeros(1, total_saved_frames);

% Number of snapshots stored so far.
save_idx = 0;

if verbose

    fprintf('LLG start [%s]: %d steps (pulse=%g ps, total=%g ps, dt=%g ps)\n', ...
        mode, time_steps, T_pulse, t_max, dt);

    t_sim_start = tic;

end


%% 9. Integrate the magnetization dynamics

% At each time step:
%   1. Evaluate the time-dependent optical magnetic field.
%   2. Construct the effective magnetic field.
%   3. Advance the magnetization using the LLG equation.
%   4. Store the selected simulation snapshots.

for step = 1:time_steps

    current_time = t_start + (step-1) * dt;
    t_envelop = A_env(step);

    % Calculate the temporal phase of the optical field.
    % The phase evolves as phi(t) = phi0_t + omega*t.
    phi_t = opt.phi0_t;

    if opt.time_evolute
        phi_t = phi_t + w_angular * current_time;
    end

    c_t = cos(phi_t);
    s_t = sin(phi_t);

    % Evaluate the real optical magnetic field:
    %
    % B(r,t) = A(t) * Re[B_complex(r) * exp(-i*phi(t))].
    %
    % The real part can be calculated from the precomputed real
    % and imaginary components:
    %
    % Re[B_complex*exp(-i*phi)] =
    % Re(B_complex)*cos(phi) + Im(B_complex)*sin(phi).

    Bx = t_envelop * (Bx_re * c_t + Bx_im * s_t);
    By = t_envelop * (By_re * c_t + By_im * s_t);
    Bz = t_envelop * (Bz_re * c_t + Bz_im * s_t);

    % Assemble the three components of the applied magnetic field
    % at every spatial mesh point.
    B_ext_field = zeros(Nx, Ny, 3);

    B_ext_field(:,:,1) = Bx;
    B_ext_field(:,:,2) = By;
    B_ext_field(:,:,3) = Bz;

    % Include the optional uniform static magnetic field.
    B_ext_field = B_ext_field + B_ext_const;

    % Calculate the effective magnetic field, including the exchange
    % field, optical magnetic field, and any optional contributions.
    B_eff = local_build_B_eff_fast( ...
        M_current, cfg.c_ex, dx, B_ext_field, ...
        cfg.c_ani, cfg.uhat);

    % Advance the magnetization by one explicit Euler LLG step
    % and normalize the updated magnetization vectors.
    M_current = local_llg_step_fast( ...
        M_current, B_eff, cfg.alpha, dt, cfg.gamma);

    % Store the updated magnetization and its topological charge
    % at the specified storage interval and at the final step.
    %
    % The stored time corresponds to the beginning of the integration
    % step, while the magnetization has already been advanced by dt.

    if mod(step-1, save_interval) == 0 || step == time_steps

        save_idx = save_idx + 1;

        t_history(save_idx) = current_time;

        Q_history(save_idx) = ...
            local_skyrmion_number_fast(M_current);

        if is_full

            saved_M(:,:,:,save_idx) = M_current;

            saved_Bx(:,:,save_idx) = Bx;
            saved_By(:,:,save_idx) = By;
            saved_Bz(:,:,save_idx) = Bz;

            % Calculate the squared magnitude of the complex transverse
            % electric field at the beam center.
            % This quantity is used to monitor the pulse strength.

            [Ex_c, Ey_c, ~] = local_E_LG_at_center_fast( ...
                current_time, cfg, opt, w_angular, t_envelop);

            I_history(save_idx) = abs(Ex_c)^2 + abs(Ey_c)^2;

        end

    end

end


%% 10. Collect the simulation results

% Remove unused elements from the preallocated storage arrays.
t_history = t_history(1:save_idx);
Q_history = Q_history(1:save_idx);

if is_full

    saved_M  = saved_M(:,:,:,1:save_idx);

    saved_Bx = saved_Bx(:,:,1:save_idx);
    saved_By = saved_By(:,:,1:save_idx);
    saved_Bz = saved_Bz(:,:,1:save_idx);

    I_history = I_history(1:save_idx);

end

if verbose
    fprintf('LLG complete in %.2f s\n', toc(t_sim_start));
end


%% 11. Evaluate the skyrmion-writing outcome

% Determine whether a Q = 1 skyrmion remains after the pulse.
%
% Q_mean_last is the mean charge over the stored post-pulse records.
% Q_std_last measures the variation of the charge over the same interval.
% A successful writing event is defined by:
%
% 0.9 <= Q_mean_last <= 1.1.

[has_skyrmion, Q_mean_last, Q_std_last] = ...
    check_skyrmion(Q_history, t_history, T_pulse);

% Calculate a separate mean charge over the final part of the pulse.
% This quantity is used to guide the selection of starting waveforms
% during pulse-shape optimization.
%
% With the default parameters, the observation window is 15-20 ps.

window_start = T_pulse - q_window_ps;
window_end = T_pulse;

q_window_mask = ...
    t_history >= window_start & t_history <= window_end;

% Require at least two recorded charge values within the observation window.
if nnz(q_window_mask) < 2

    error(['At least two samples are required in the final pulse window. ' ...
        'Increase q_window_ps or reduce the interval between saved samples.']);

end

Q_mean_window = mean(Q_history(q_window_mask));


%% 12. Return the simulation output

% Full mode returns the recorded time evolution.
% Both modes return the same writing label and charge statistics.

if is_full

    t_history_output = t_history;
    Q_history_output = Q_history;

else

    t_history_output = [];
    Q_history_output = [];

end

% Collect the simulation results in a structure.
% has_skyrmion is the binary success label.
% All topological-charge quantities are dimensionless.

result = struct( ...
    't_history', t_history_output, ...
    'Q_history', Q_history_output, ...
    'I_history', I_history, ...
    'saved_M', saved_M, ...
    'saved_Bx', saved_Bx, ...
    'saved_By', saved_By, ...
    'saved_Bz', saved_Bz, ...
    'has_skyrmion', has_skyrmion, ...
    'Q_mean_last', Q_mean_last, ...
    'Q_std_last', Q_std_last, ...
    'Q_mean_window', Q_mean_window, ...
    'q_window_ps', q_window_ps, ...
    'timewindow', T_pulse, ...
    'beam_waist', opt.w0, ...
    'frequency', f_c, ...
    'E_0', E0, ...
    'cfg', cfg, ...
    'opt', opt, ...
    'theta', theta, ...
    'n_frames', save_idx, ...
    'mode', mode);

end


%% Local function 1: Convert the input to double precision

function y = to_double_local(x)

% Extract the numerical values from a dlarray when necessary
% and convert them to double precision for the LLG simulation.

    if isa(x, 'dlarray')
        y = double(extractdata(x));
    else
        y = double(x);
    end

end


%% Local function 2: Calculate the spatial LG mode

function [u_spatial, w_angular] = ...
    local_precompute_LG_spatial(x, y, z, cfg, options)

% Calculate the complex spatial amplitude of the Laguerre-Gaussian
% optical field, including the electric-field prefactor E0.
%
% The spatial mode is dimensionless and contains no additional
% normalization factor of 1/w0.

    % Coordinates relative to the center and focal plane of the beam.
    X = (x - cfg.xc);
    Y = (y - cfg.yc);
    Z = (z - cfg.z0);

    % Optical beam parameters.
    freq = options.freq;
    E0   = options.E0;
    w0   = options.w0;
    n    = options.n;

    p = options.p;
    l = options.l;
    c = options.c;

    % Angular frequency (rad/ps), wave number (rad/mm),
    % and Rayleigh range (mm).
    w_angular = 2 * pi * freq;
    k = w_angular / c;
    zR = (n * k * w0 ^ 2 / 2);

    % Beam radius at longitudinal coordinate Z.
    wz = w0 * sqrt(1 + (Z / zR) .^ 2);

    % Cylindrical coordinates in the transverse plane.
    r = sqrt(X .^ 2 + Y .^ 2);
    phi = angle(X + 1j * Y);

    % Gouy phase of the Laguerre-Gaussian mode.
    phiGouy = (2 * p + abs(l) + 1) * atan(Z / zR);

    % Associated Laguerre polynomial.
    Lpl = laguerreL(p, abs(l), 2 * r .^ 2 ./ wz .^ 2);

    % Dimensionless LG normalization coefficient.
    Cpl = sqrt(2 * factorial(p) / pi / factorial(p + abs(l)));

    % Complex spatial electric-field amplitude.
    % The complex denominator Z-i*zR combines the Gaussian radial
    % attenuation and the wavefront-curvature phase.

    u_spatial = E0 * Cpl * ...
        (sqrt(2) * r ./ wz) .^ (abs(l)) .* Lpl .* (w0 ./ wz) .* ...
        exp(-1j * phiGouy + 1j * ...
        (l * phi + k * Z + k * r .^ 2 ./ (2 * (Z - 1j * zR))));

end


%% Local function 3: Calculate the longitudinal magnetic field

function Bz_c = local_precompute_Bz_from_A(Ax_c, Ay_c, dx, dy)

% Calculate the longitudinal magnetic-field component from the curl
% of the complex electromagnetic vector potential:
%
% Bz = dAy/dx - dAx/dy.

    [Nx, Ny] = size(Ax_c);

    Bz_c = zeros(Nx, Ny);

    % Evaluate the spatial derivatives using centered finite differences
    % at the interior mesh points.

    dAy_dx = ...
        (Ay_c(3:Nx, 2:Ny-1) - Ay_c(1:Nx-2, 2:Ny-1)) / (2 * dx);

    dAx_dy = ...
        (Ax_c(2:Nx-1, 3:Ny) - Ax_c(2:Nx-1, 1:Ny-2)) / (2 * dy);

    Bz_c(2:Nx-1, 2:Ny-1) = dAy_dx - dAx_dy;

    % Use one-sided finite differences along the x direction
    % at the two x boundaries.

    Bz_c(1, 2:Ny-1) = ...
        (Ay_c(2, 2:Ny-1) - Ay_c(1, 2:Ny-1))/dx ...
        - (Ax_c(1, 3:Ny) - Ax_c(1, 1:Ny-2))/(2*dy);

    Bz_c(Nx, 2:Ny-1) = ...
        (Ay_c(Nx, 2:Ny-1) - Ay_c(Nx-1, 2:Ny-1))/dx ...
        - (Ax_c(Nx, 3:Ny) - Ax_c(Nx, 1:Ny-2))/(2*dy);

    % The longitudinal field at the outer y boundaries,
    % including the four corners, retains its initialized zero value.

end


%% Local function 4: Evaluate the electric field at the beam center

function [Ex, Ey, Ez] = local_E_LG_at_center_fast( ...
    t, cfg, options, w_angular, t_envelop)

% Calculate the complex electric-field components at the beam center.
% These quantities are used to monitor the temporal pulse strength.

    phi_t = options.phi0_t;

    if options.time_evolute
        phi_t = phi_t + w_angular * t;
    end

    p = options.p;
    l = options.l;
    E0 = options.E0;

    % The LG spatial amplitude vanishes on the beam axis
    % for a nonzero orbital angular momentum index.

    if l == 0

        Cpl = sqrt(2 * factorial(p) / pi / factorial(p));
        u_center = E0 * Cpl;

    else

        u_center = 0;

    end

    % Determine the amplitudes and relative phase of the two
    % transverse electric-field components.

    pol_m_x = cos(options.phi0_xy);
    pol_m_y = sin(options.phi0_xy);

    Ex = u_center * exp(-1j * phi_t) * pol_m_x * t_envelop;

    Ey = u_center * ...
        exp(-1j * (phi_t + options.s * pi / 2)) * ...
        pol_m_y * t_envelop;

    % The prescribed electric field is transverse.
    Ez = 0;

end


%% Local function 5: Perform one LLG integration step

function M_next = local_llg_step_fast(M, B_total, alpha, dt, gamma)

% Advance the magnetization using the explicit form of the LLG equation:
%
% dm/dt = -gamma/(1 + alpha^2) *
%         [m x B_eff + alpha*m x (m x B_eff)].
%
% Explicit Euler integration is followed by local normalization
% to preserve the unit magnitude of the magnetization.

    % Extract the magnetization components at every mesh point.
    Mx = M(:,:,1);
    My = M(:,:,2);
    Mz = M(:,:,3);

    % Extract the corresponding effective magnetic-field components.
    Bx = B_total(:,:,1);
    By = B_total(:,:,2);
    Bz = B_total(:,:,3);

    % Calculate the first cross product m x B_eff.
    % This term describes the precession of the magnetization
    % around the effective magnetic field.

    cx = My .* Bz - Mz .* By;
    cy = Mz .* Bx - Mx .* Bz;
    cz = Mx .* By - My .* Bx;

    % Calculate the second cross product m x (m x B_eff).
    % This term contributes to Gilbert damping.

    c2x = My .* cz - Mz .* cy;
    c2y = Mz .* cx - Mx .* cz;
    c2z = Mx .* cy - My .* cx;

    % Multiply the right-hand side of the LLG equation by dt
    % to obtain the magnetization increment for this time step.

    coeff = gamma * dt / (1 + alpha^2);

    M_next_x = Mx - coeff * (cx + alpha * c2x);
    M_next_y = My - coeff * (cy + alpha * c2y);
    M_next_z = Mz - coeff * (cz + alpha * c2z);

    % Calculate the magnitude of each updated magnetization vector.
    norm_m = sqrt(M_next_x.^2 + M_next_y.^2 + M_next_z.^2);

    % Numerical protection against division by a nearly zero magnitude.
    norm_m(norm_m < 1e-12) = 1.0;

    % Normalize the magnetization at every mesh point.
    M_next = cat(3, ...
        M_next_x ./ norm_m, ...
        M_next_y ./ norm_m, ...
        M_next_z ./ norm_m);

end


%% Local function 6: Construct the effective magnetic field

function B_eff = local_build_B_eff_fast( ...
    M, c_ex, dx, B_ext, c_ani, uhat)

% Calculate the effective magnetic field:
%
% B_eff = B_ex + B_ani + B_ext.
%
% B_ex  : Exchange field.
% B_ani : Optional magnetic anisotropy field.
% B_ext : Optical magnetic field and any static applied field.
%
% The anisotropy and static applied field are zero in this study.

    % The exchange field is proportional to the spatial Laplacian
    % of each magnetization component.

    B_ex = zeros(size(M));

    B_ex(:,:,1) = c_ex * local_laplacian_fast(M(:,:,1), dx);
    B_ex(:,:,2) = c_ex * local_laplacian_fast(M(:,:,2), dx);
    B_ex(:,:,3) = c_ex * local_laplacian_fast(M(:,:,3), dx);

    % Optional uniaxial anisotropy field.
    % uhat specifies the anisotropy axis and c_ani its field coefficient.
    % The corresponding field is proportional to (m dot uhat)*uhat.

    u_tensor = reshape(uhat, 1, 1, 3);

    B_ani = c_ani * sum(M .* u_tensor, 3) .* u_tensor;

    % Sum all contributions to the effective magnetic field.
    B_eff = B_ex + B_ani + B_ext;

end


%% Local function 7: Evaluate the spatial Laplacian

function lap = local_laplacian_fast(f, dx)

% Calculate the two-dimensional Laplacian of a scalar field
% using a five-point finite-difference stencil.
%
% Homogeneous Neumann boundary conditions impose a vanishing
% normal derivative at the outer boundaries.
%
% The grid is uniformly spaced, with dx = dy.

    [Nx, Ny] = size(f);

    lap = zeros(Nx, Ny);

    % At an interior mesh point, use the four nearest neighbors:
    %
    % Laplacian(f) =
    % [f(i+1,j) + f(i-1,j) + f(i,j+1) + f(i,j-1)
    %  - 4*f(i,j)] / dx^2.

    lap(2:Nx-1, 2:Ny-1) = ...
        f(3:Nx, 2:Ny-1) + f(1:Nx-2, 2:Ny-1) + ...
        f(2:Nx-1, 3:Ny) + f(2:Nx-1, 1:Ny-2) ...
        - 4 * f(2:Nx-1, 2:Ny-1);

    % At the outer boundaries, reflect the missing neighboring
    % grid value into the computational domain.
    % This implements a zero normal derivative.

    lap(1, 2:Ny-1) = ...
        2*f(2, 2:Ny-1) + f(1, 3:Ny) + f(1, 1:Ny-2) ...
        - 4 * f(1, 2:Ny-1);

    lap(Nx, 2:Ny-1) = ...
        2*f(Nx-1, 2:Ny-1) + f(Nx, 3:Ny) + f(Nx, 1:Ny-2) ...
        - 4 * f(Nx, 2:Ny-1);

    lap(2:Nx-1, 1) = ...
        2*f(2:Nx-1, 2) + f(3:Nx, 1) + f(1:Nx-2, 1) ...
        - 4 * f(2:Nx-1, 1);

    lap(2:Nx-1, Ny) = ...
        2*f(2:Nx-1, Ny-1) + f(3:Nx, Ny) + f(1:Nx-2, Ny) ...
        - 4 * f(2:Nx-1, Ny);

    % At the four corners, apply the reflected-neighbor condition
    % in both spatial directions.

    lap(1, 1) = ...
        2*f(2, 1) + 2*f(1, 2) - 4*f(1, 1);

    lap(Nx, 1) = ...
        2*f(Nx-1, 1) + 2*f(Nx, 2) - 4*f(Nx, 1);

    lap(1, Ny) = ...
        2*f(2, Ny) + 2*f(1, Ny-1) - 4*f(1, Ny);

    lap(Nx, Ny) = ...
        2*f(Nx-1, Ny) + 2*f(Nx, Ny-1) - 4*f(Nx, Ny);

    % Divide by the square of the spatial grid spacing.
    % The resulting Laplacian has units of mm^(-2) for a
    % dimensionless input field.

    lap = lap / (dx * dx);

end


%% Local function 8: Calculate the total topological charge

function Q = local_skyrmion_number_fast(M)

% Calculate the total topological charge using the signed solid angles
% subtended by neighboring unit magnetization vectors.
%
% Each square spatial cell is divided into two counterclockwise
% triangles:
%
%   Triangle 1: (00, 10, 11)
%   Triangle 2: (00, 11, 01)
%
% For three unit vectors a, b, and c, the signed solid angle is
%
% Omega = 2*atan2(a dot (b x c),
%                 1 + a dot b + b dot c + c dot a).
%
% The total topological charge is the sum of all signed solid angles
% divided by 4*pi.

    % Extract the magnetization vectors at the four vertices
    % of every square spatial cell.

    m00 = M(1:end-1, 1:end-1, :);
    m10 = M(2:end,   1:end-1, :);
    m11 = M(2:end,   2:end,   :);
    m01 = M(1:end-1, 2:end,   :);

    % First triangle: (m00, m10, m11).
    %
    % Calculate the scalar triple product in the numerator
    % and the pairwise dot products in the denominator.

    cross1 = cross(m10, m11, 3);

    num1 = sum(m00 .* cross1, 3);

    den1 = 1 ...
        + sum(m00.*m10, 3) ...
        + sum(m10.*m11, 3) ...
        + sum(m11.*m00, 3);

    % Signed solid angle of the first triangle.
    omega1 = 2 * atan2(num1, den1);

    % Second triangle: (m00, m11, m01).
    % Use the same counterclockwise orientation.

    cross2 = cross(m11, m01, 3);

    num2 = sum(m00 .* cross2, 3);

    den2 = 1 ...
        + sum(m00.*m11, 3) ...
        + sum(m11.*m01, 3) ...
        + sum(m01.*m00, 3);

    % Signed solid angle of the second triangle.
    omega2 = 2 * atan2(num2, den2);

    % Sum the solid angles over all spatial cells.
    % Each solid angle is already integrated over its triangle,
    % so no additional factor of dx*dy is required.

    Q = sum(omega1(:) + omega2(:)) / (4 * pi);

end