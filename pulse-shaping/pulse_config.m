%% pulse_config.m
% Define the physical parameters and temporal representation of the pulse.

function cfg = pulse_config()

% Physical parameters
cfg.E0 = 20;  % Electric-field amplitude prefactor (GV/m),
              % multiplying the dimensionless LG mode and temporal envelope.
cfg.f_c      = 0.5;   % Optical frequency (THz)
cfg.T_pulse  = 20;    % Total pulse duration (ps)

% Temporal discretization
cfg.Nt_pulse = 2000;  % Number of uniformly spaced pulse envelope samples

% Envelope parameterization
cfg.K        = 20;    % Total number of uniformly spaced control points 
% The envelope is fixed to zero at both pulse boundaries.
% Only the interior control amplitudes are adjustable.
cfg.n_free   = cfg.K - 2;  % Number of independent optimization variables

end