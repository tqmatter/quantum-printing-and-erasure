%% generate_pulse.m
% Construct the temporal pulse envelope and the corresponding
% electric-field waveform from the envelope control amplitudes.
%
% Input:
%   theta - Envelope amplitudes at uniformly spaced interior
%           control times. Each column represents one pulse.
%           By default, each pulse has 18 adjustable amplitudes.
%           The envelope is fixed to zero at t = 0 and t = T.
%
% The pulse envelope A(t) is constructed using piecewise cubic
% Hermite interpolation (PCHIP).
%
% Output fields:
%   t       - Uniformly spaced time samples (ps).
%   A_t     - Dimensionless temporal pulse envelope.
%   E_t     - Temporal electric-field component (GV/m),
%             calculated as E0 * A(t) * cos(2*pi*f_c*t),
%             with fixed spatial and polarization factors omitted.
%   energy  - Pulse energy measure defined in the paper:
%             U = E0^2 * integral(A(t)^2 dt), in (GV/m)^2 ps.
%   a_full  - Complete vector of control amplitudes obtained
%             by adding two zero-valued endpoints to theta:
%             a_full = [0; theta; 0].
%             Returned for single-pulse input only.

function pulse = generate_pulse(theta, varargin)

%% 1. Pulse parameters
% The pulse parameters are fixed in this study, but the function allows
% users to specify different parameters without modifying pulse_config.m.

% Load the default pulse configuration.
pc = pulse_config();

% Allow individual pulse parameters to be specified when
% calling this function.
p = inputParser;

addParameter(p, 'f_c', pc.f_c);
addParameter(p, 'T',   pc.T_pulse);
addParameter(p, 'Nt',  pc.Nt_pulse);
addParameter(p, 'K',   pc.K);
addParameter(p, 'E0',  pc.E0);

parse(p, varargin{:});

f_c = p.Results.f_c;  % Optical frequency (THz)
T   = p.Results.T;    % Pulse duration (ps)
Nt  = p.Results.Nt;   % Number of envelope samples
K   = p.Results.K;    % Number of control points
E0  = p.Results.E0;   % Electric-field amplitude prefactor (GV/m)

%% 2. Temporal discretization

% Uniformly spaced times at which the pulse envelope is evaluated.
t = linspace(0, T, Nt)';

% Time interval between adjacent envelope samples.
dt = t(2) - t(1);

% Uniformly spaced times at which the envelope amplitudes
% are specified by the control parameters.
ctrl_t = linspace(0, T, K)';

%% 3. Construct the pulse envelope

% A vector represents a single pulse.
% A matrix represents multiple pulses, one per column.
is_batch = ~isvector(theta);

if ~is_batch

    % Convert the control amplitudes into a column vector.
    theta = theta(:);

    % Include the fixed zero-amplitude endpoints.
    a_full = embed_endpoints(theta, K);

    % Construct the envelope using PCHIP interpolation.
    % This implementation also supports automatic differentiation.
    A_t = pchip_dlarray(a_full, ctrl_t, t);

    % Calculate the temporal electric-field component.
    E_t = E0 .* A_t .* cos(2*pi*f_c*t);

    % Evaluate U = E0^2 * integral(A(t)^2 dt)
    % by summing over the uniformly spaced time samples.
    energy = E0^2 * (sum(abs(A_t).^2) * dt);

    % Collect the pulse waveform and its energy.
    pulse = struct( ...
        't',       t, ...
        'A_t',     A_t, ...
        'E_t',     E_t, ...
        'energy',  energy, ...
        'a_full',  a_full);

else

    %% Generate multiple pulses

    % Determine the number of adjustable controls and pulses.
    [n_free, N] = size(theta);

    if n_free ~= K-2
        error('Each pulse must contain %d adjustable amplitudes.', K-2);
    end

    % Allocate arrays for the envelopes, electric fields,
    % and energies of all pulses.
    A_all = zeros(Nt, N);
    E_all = zeros(Nt, N);
    En    = zeros(1, N);

    for k = 1:N

        % Add the two fixed zero-amplitude endpoints.
        a_full = [0; theta(:,k); 0];

        % Construct the envelope using MATLAB's PCHIP interpolation.
        A_k = interp1(ctrl_t, a_full, t, 'pchip');

        % Enforce nonnegative envelope amplitudes.
        A_k = max(A_k, 0);

        % Store the temporal envelope.
        A_all(:,k) = A_k;

        % Calculate the temporal electric-field component.
        E_all(:,k) = E0 .* A_k .* cos(2*pi*f_c*t);

        % Calculate the integrated pulse energy measure.
        En(k) = E0^2 * (sum(A_k.^2) * dt);

    end

    % Collect the waveforms and their energies.
    pulse = struct( ...
        't',      t, ...
        'A_t',    A_all, ...
        'E_t',    E_all, ...
        'energy', En);

end

end


%% Local function: impose zero-amplitude endpoints

function a_full = embed_endpoints(theta, K)

% Accept either the interior control amplitudes or the
% complete set of control amplitudes.
% In both cases, the first and last amplitudes are fixed to zero.

    if numel(theta) == K

        a_full = theta(:);

        a_full(1)   = 0 * a_full(1);
        a_full(end) = 0 * a_full(end);

    elseif numel(theta) == K-2

        z = theta(1) * 0;

        a_full = [z; theta(:); z];

    else

        error('theta must contain %d or %d amplitudes.', K-2, K);

    end

end
