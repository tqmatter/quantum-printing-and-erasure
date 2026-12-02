%% prepare_dataset_schema.m
% Organize and validate the simulation dataset before adding or saving
% new samples.
% Determine success labels from the mean post-pulse topological charge
% and ensure that every waveform has its corresponding physical parameters.
% Update the sample counts and test-set information.
% This function only processes existing data.

% Inputs: D is a structure containing pulse controls, measured charges, and
% physical descriptors. legacy_beam_waist_mm provides a fallback waist when
% an older dataset has no explicit waist metadata.
% Outputs: D contains aligned fields and labels; report summarizes relabeling.
function [D, report] = prepare_dataset_schema(D, legacy_beam_waist_mm)

% If the beam waist is not specified, use the value of 1 mm
% adopted in this study.
if nargin < 2

    legacy_beam_waist_mm = 1.0;
end
% Each column of theta_all is one simulated pulse; use this as the common
% sample count for validating every per-sample field.
if ~isfield(D, 'theta_all') || ~ismatrix(D.theta_all)
    error('Dataset is missing a valid theta_all.');
end
N = size(D.theta_all, 2);
if ~isfield(D, 'Q_mean_all') || numel(D.Q_mean_all) ~= N
    error('Q_mean_all count must match the number of theta_all samples.');
end
% Make one row of the measured post-pulse Q values and record the previous
% class count when labels already exist.
q = double(reshape(D.Q_mean_all, 1, []));
report.old_success = NaN;
report.changed_labels = NaN;
if isfield(D, 'labels') && numel(D.labels) == N
    old_labels = double(reshape(D.labels, 1, []));
    report.old_success = sum(old_labels == 1);
else
    old_labels = [];
end

% Apply the same inclusive Q criterion as check_skyrmion to every sample.
D.labels = double(q >= 0.9 & q <= 1.1);
if ~isempty(old_labels)
    report.changed_labels = sum(old_labels ~= D.labels);
end
% Record the number of successes and nonfinite measured charges for inspection.
report.new_success = sum(D.labels == 1);
report.nonfinite_q = sum(~isfinite(q));

% Each physical descriptor needs one value per waveform. If a field is absent,
% recover the common value from the configuration stored with the dataset.
spec = {'timewindow_all', 'T_pulse'; 'frequency_all', 'f_c'; 'E_0_all', 'E0'};
for k = 1:size(spec, 1)
    name = spec{k, 1};
    pc_name = spec{k, 2};
    if ~isfield(D, name)
        if ~isfield(D, 'pc') || ~isfield(D.pc, pc_name)
            error('Missing %s and original pc.%s; cannot infer physical parameters for existing samples.', name, pc_name);
        end
        D.(name) = D.pc.(pc_name);
    end
    D.(name) = physical_row(D.(name), N, name);
end
% Prefer an explicitly stored beam waist. Otherwise use the beam configuration
% or the caller's fallback, then expand it to one value per sample.
if ~isfield(D, 'beam_waist_all')
    if isfield(D, 'opt') && isfield(D.opt, 'w0')
        D.beam_waist_all = D.opt.w0;
    else
        D.beam_waist_all = legacy_beam_waist_mm;
    end
end
D.beam_waist_all = physical_row(D.beam_waist_all, N, 'beam_waist_all');

% Remove redundant fields describing amplitude scaling
% and the definition of the mean topological charge.
% The dataset directly stores the final control amplitudes
% and the post-pulse mean topological charge.
if isfield(D, 'theta_divisor_all'), D = rmfield(D, 'theta_divisor_all'); end
if isfield(D, 'theta_divisor_field'), D = rmfield(D, 'theta_divisor_field'); end

if isfield(D, 'Q_mean_is_postpulse_all')
    D = rmfield(D, 'Q_mean_is_postpulse_all');
end
if isfield(D, 'Q_mean_definition')
    D = rmfield(D, 'Q_mean_definition');
end
% Record the precise success criterion and physical units alongside the data.
D.dataset_schema_version = 2;
D.label_q_bounds = [0.9, 1.1];
D.label_rule = '0.9 <= Q_mean_all <= 1.1; inclusive; no additional conditions';
D.physical_input_units = struct('timewindow_all', 'ps', ...
    'beam_waist_all', 'mm', 'frequency_all', 'THz', 'E_0_all', 'GV/m');
% Update the dataset size and, when present, preserve the stored held-out flags.
% N_train here counts all non-test records, including a future validation split.
D.N_samples = N;
if isfield(D, 'is_test')
    if numel(D.is_test) ~= N, error('is_test count does not match the sample count.'); end
    D.is_test = logical(reshape(D.is_test, 1, []));
    D.N_test = sum(D.is_test);
    D.N_test_samples = D.N_test;
    D.N_train = N-D.N_test;
    D.test_fraction_actual = D.N_test/max(N, 1);
end
end

function values = physical_row(values, N, name)
% Expand and validate per-sample physical descriptors.
% Convert a common scalar to N identical values, or reshape a per-sample
% vector to a row. A field must describe all N waveforms.

values = double(values);
if isscalar(values)
    values = repmat(values, 1, N);
elseif isvector(values) && numel(values) == N
    values = reshape(values, 1, []);
else
    error('%s must be a scalar or a vector of N elements.', name);
end
if strcmp(name, 'E_0_all')
    % Duration, beam waist, and frequency must be positive; zero field is allowed
    % for an electric-field scale.
    invalid = ~isfinite(values) | values < 0;
else
    invalid = ~isfinite(values) | values <= 0;
end
if any(invalid)
    error('%s contains invalid physical parameters: duration, waist, and frequency must be positive; E0 must be nonnegative.', name);
end
end
