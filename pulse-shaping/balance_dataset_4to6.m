%% balance_dataset_4to6.m
% Adjust the ratio of successful to unsuccessful samples to
% approximately 40% : 60%.
%
% The relative numbers of successful and unsuccessful samples
% affect the effectiveness of CNN training. An excessively
% imbalanced dataset may cause the network to favor the
% more frequently occurring outcome.
%
% To maintain sufficient representation of both outcomes,
% retain all successful samples and randomly select a subset
% of unsuccessful samples.
%
% Remove the corresponding records from all dataset fields
% to preserve the association between each pulse and its properties.
% The training and test assignments of retained samples remain unchanged.
%
% Back up the input dataset before saving the balanced dataset.

% Curation is a separate operation. Run it on a working copy if the supplied
% paper dataset must remain unchanged.
clear; clc;

%% Input path and random seed
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end

% Read the existing dataset and use a fixed seed for reproducible subsampling.
data_file = fullfile(script_dir, 'dataset_real.mat');

random_seed = 20261026;

if ~isfile(data_file)
    error('Cannot find dataset: %s', data_file);
end

D = load(data_file);

%% Validate the dataset fields
% Require the theta control-matrix, measured charges, energy, test membership, and
% physical descriptors before selecting any records.
required_fields = {
    'theta_all'
    'labels'
    'Q_mean_all'
    'Q_mean_window_all'
    'E_all'
    'is_test'
    'timewindow_all'
    'beam_waist_all'
    'frequency_all'
    'E_0_all'
};

for k = 1:numel(required_fields)
    name = required_fields{k};
    if ~isfield(D, name)
        error('Dataset is missing field: %s', name);
    end
end

% Use the number of control-vector columns as the dataset sample count.
N_old = size(D.theta_all, 2);
labels_old = double(D.labels(:));

if numel(labels_old) ~= N_old
    error('labels count does not match the number of theta_all samples.');
end

if any(~ismember(labels_old, [0, 1]))
    error('labels must contain only zero and one.');
end

if numel(D.Q_mean_all) ~= N_old
    error('Q_mean_all count does not match the sample count.');
end

% Check that the stored labels agree with the post-pulse Q criterion.
q_mean = double(D.Q_mean_all(:));
expected_labels = double(q_mean >= 0.9 & q_mean <= 1.1);

if any(labels_old ~= expected_labels)
    error(['labels are inconsistent with the success criterion 0.9 <= Q_mean_all <= 1.1.' ...
        'Update the labels before running this script.']);
end

% Every per-sample vector must refer to exactly the same number of pulses.
vector_fields = {
    'labels'
    'Q_mean_all'
    'Q_mean_window_all'
    'E_all'
    'is_test'
};

for k = 1:numel(vector_fields)
    name = vector_fields{k};
    if ~isvector(D.(name)) || numel(D.(name)) ~= N_old
        error('%s must be a vector containing %d elements.', name, N_old);
    end
end

% A common physical setting may be stored as a scalar. Expand it so it can
% be indexed together with the other sample fields.
physical_fields = {
    'timewindow_all'
    'beam_waist_all'
    'frequency_all'
    'E_0_all'
};

for k = 1:numel(physical_fields)
    name = physical_fields{k};
    values = D.(name);

    if isscalar(values)
        D.(name) = repmat(values, 1, N_old);
    elseif ~isvector(values) || numel(values) ~= N_old
        error('%s must be a scalar or a vector containing %d elements.', ...
            name, N_old);
    end
end

if any(~ismember(double(D.is_test(:)), [0, 1]))
    error('is_test must contain only zero and one.');
end

%% Determine retained class counts
% Separate successful and unsuccessful waveforms using their LLG labels.
success_idx = find(labels_old == 1);
failure_idx = find(labels_old == 0);

N_success = numel(success_idx);
N_failure_old = numel(failure_idx);

if N_success == 0
    error('No successful samples; cannot construct a 4:6 success-to-failure ratio.');
end

% To retain all successes at a success:failure ratio of 4:6, retain
% approximately (6/4)*N_success failures.
N_failure_keep = round(N_success * 6 / 4);

fprintf('Input dataset: %d samples.\n', N_old);
fprintf('Success: %d; failure: %d; success fraction: %.4f%%.\n', ...
    N_success, N_failure_old, 100*N_success/N_old);
fprintf('Target retained counts: success %d; failure %d.\n', ...
    N_success, N_failure_keep);

% The target is rounded to the nearest integer when an exact ratio is
% impossible using whole samples.
if mod(N_success, 2) ~= 0
    fprintf(['An odd success count cannot give an exact integer 4:6 ratio by removing failures alone.\n' ...
        'Retaining every success and using the nearest integer failure count.\n']);
end

if N_failure_old < N_failure_keep
    error(['Only %d failure samples are available; the target requires %d.' ...
        'Removing failures alone cannot achieve the target ratio.'], ...
        N_failure_old, N_failure_keep);
end

if N_failure_old == N_failure_keep
    fprintf('The counts already meet the target; the input file is unchanged.\n');
    return;
end

%% Select failures uniformly without replacement
rng(random_seed, 'twister');

% Draw a subset of failure indices without replacement, so no record is
% duplicated by the curation procedure.
random_order = randperm(N_failure_old, N_failure_keep);
failure_keep_idx = failure_idx(random_order);

% Combine every success with the selected failures. Sorting preserves their
% relative ordering in the input dataset.
keep_idx = sort([success_idx; failure_keep_idx]);

N_new = numel(keep_idx);
N_deleted = N_old - N_new;

fprintf('Randomly removing %d failure samples.\n', N_deleted);

%% Apply the same selection to all sample fields

% Apply the same retained indices to vectors or matrices whose dimensions
% correspond to samples; scalar and other metadata remain unchanged.
names = fieldnames(D);

for k = 1:numel(names)
    name = names{k};
    value = D.(name);

    if ~(isnumeric(value) || islogical(value) || ...
            iscell(value) || isstring(value))
        continue;
    end

    % Keep vector fields aligned and preserve their original row/column shape.
    if isvector(value) && numel(value) == N_old
        if isrow(value)
            D.(name) = reshape(value(keep_idx), 1, []);
        else
            D.(name) = reshape(value(keep_idx), [], 1);
        end

    % Select the sample dimension of matrix fields, including theta_all.
    elseif ismatrix(value) && size(value, 2) == N_old
        D.(name) = value(:, keep_idx);

    elseif ismatrix(value) && size(value, 1) == N_old
        D.(name) = value(keep_idx, :);
    end
end

%% Update dataset counts
% Recalculate sample counts and the fraction of retained held-out data.
% The original test flags of retained samples are preserved.
D.N_samples = N_new;

D.is_test = logical(reshape(D.is_test, 1, []));
D.N_test = sum(D.is_test);
D.N_test_samples = D.N_test;
D.N_train = N_new - D.N_test;
D.test_fraction_actual = D.N_test / N_new;

labels_new = double(D.labels(:));

% Verify that the retained sample counts and both class counts are correct
% before writing any replacement file.
if size(D.theta_all, 2) ~= N_new
    error('Incorrect retained theta_all count; the input file is unchanged.');
end

if sum(labels_new == 1) ~= N_success
    error('The success count changed; the input file is unchanged.');
end

if sum(labels_new == 0) ~= N_failure_keep
    error('Incorrect retained failure count; the input file is unchanged.');
end

%% Verify, back up, and replace the working dataset
% Create a temporary file in the same directory and register cleanup in case
% an error occurs before the replacement succeeds.
temporary_file = [tempname(script_dir), '.mat'];
cleanup = onCleanup(@() delete_temp_file(temporary_file));

save(temporary_file, '-struct', 'D', '-v7.3');

% Read back the written controls, labels, and test flags to confirm that the
% temporary MAT file contains the intended records.
saved = load(temporary_file, 'theta_all', 'labels', 'is_test');

if ~isequaln(saved.theta_all, D.theta_all) || ...
        ~isequaln(saved.labels, D.labels) || ...
        ~isequaln(saved.is_test, D.is_test)
    error('Temporary-file validation failed; the input dataset is unchanged.');
end

clear saved;

% Save a timestamped copy of the complete input dataset first, so the full
% unfiltered data remain available after curation.
backup_dir = fullfile(script_dir, 'dataset_backups');
if ~isfolder(backup_dir)
    mkdir(backup_dir);
end

stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss_SSS'));
backup_file = fullfile(backup_dir, ...
    ['dataset_real_before_balance_', stamp, '.mat']);

[ok, msg] = copyfile(data_file, backup_file);
if ~ok
    error('Backup failed; the input dataset was not replaced: %s', msg);
end

% Replace the working file only after the backup and temporary-file check.
[ok, msg] = movefile(temporary_file, data_file, 'f');
if ~ok
    error('Dataset replacement failed: %s. The original backup is at: %s', ...
        msg, backup_file);
end

%% Report the retained dataset
fprintf('\nProcessing complete.\n');
fprintf('Removed failures: %d.\n', N_deleted);
fprintf('New sample count: %d.\n', N_new);
fprintf('Success: %d; failure: %d.\n', ...
    sum(labels_new == 1), sum(labels_new == 0));
fprintf('Success:failure = %.4f%% : %.4f%%.\n', ...
    100*mean(labels_new == 1), 100*mean(labels_new == 0));
fprintf('Non-test samples: %d; test samples: %d.\n', ...
    D.N_train, D.N_test);
fprintf('Updated dataset: %s\n', data_file);
fprintf('Complete input backup: %s\n', backup_file);

% This helper removes the temporary file if an interrupted operation leaves it behind.
function delete_temp_file(path)
% Remove a leftover temporary file when the cleanup handler is invoked.

if isfile(path)
    delete(path);
end
end
