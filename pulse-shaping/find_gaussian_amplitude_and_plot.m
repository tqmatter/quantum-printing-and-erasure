%% find_gaussian_amplitude_and_plot.m
% Search the amplitude of a fixed centered Gaussian reference envelope.
% Recover the dataset minimum, verify it by LLG, scan Gaussian amplitudes,
% and refine the lowest successful sampled interval. Width and center remain
% fixed. Save completed simulations and display comparison figures.
% The result is the lowest successful sampled Gaussian amplitude.

%% find_gaussian_amplitude_and_plot.m

clc;

%% Locate the dataset

% Locate all input files relative to the script, regardless of the current folder.
pipeline_dir = fileparts(mfilename('fullpath'));

dataset_file = fullfile(pipeline_dir, 'dataset_real.mat');

addpath(pipeline_dir);

pc = pulse_config();
D = load(dataset_file);

%% Simulation and fixed-Gaussian settings

% Store the physical and numerical conditions together so every Gaussian
% simulation is directly comparable to the selected dataset waveform.
S = struct();
S.pc = pc;

% The beam waist is fixed to the paper value (mm). Read the integration
% duration, time step, mesh, and charge window from the supplied dataset.
S.beam_waist = 1.0;

S.t_max = double(D.t_max);
S.dt = double(D.dt);
S.save_interval = double(D.save_interval);
S.grid_num = double(D.grid_num);
S.q_window_ps = double(D.q_window_ps);

% Fix the Gaussian center at T/2 and its standard deviation at T/6.
% Only the overall envelope amplitude is varied during the search.
S.gaussian_center = pc.T_pulse/2;
S.gaussian_sigma = pc.T_pulse/6;

% Start with amplitude increments of 0.02, then divide the search increment
% by ten in each of three refinement rounds.
S.coarse_step = 0.02;

S.refinement_divisions = 10;
S.refinement_rounds = 3;

% Simulations may be evaluated in batches of eight. Each individual LLG run
% is independent, so parallel execution does not change the search criteria.
S.use_parallel = true;
S.workers = 8;
S.batch_size = 8;

%% Create search output paths

% New search records are written separately from the supplied reference file.
result_dir = fullfile( ...
    pipeline_dir, 'results', 'gaussian');

if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

% Use a timestamp so multiple search runs have different output names.
run_id = datestr(now, 'yyyymmdd_HHMMSS');

S.checkpoint_file = fullfile(result_dir, ...
    ['gaussian_amplitude_search_' run_id '.mat']);

S.new_data_file = fullfile(result_dir, ...
    ['dataset_gaussian_amplitude_' run_id '.mat']);

%% Select the lowest-energy successful dataset waveform

% Require the same duration, waist, frequency, and electric-field scale as
% the Gaussian reference to make the energy comparison meaningful.
same_physics = ...
    abs(double(D.timewindow_all(:)') - pc.T_pulse) < 1e-9 & ...
    abs(double(D.beam_waist_all(:)') - S.beam_waist) < 1e-9 & ...
    abs(double(D.frequency_all(:)') - pc.f_c) < 1e-9 & ...
    abs(double(D.E_0_all(:)') - pc.E0) < 1e-9;

% Read the measured mean post-pulse charge and stored energy for each sample.
Q_dataset = double(D.Q_mean_all(:)');
E_dataset = double(D.E_all(:)');

success_dataset = ...
    Q_dataset >= 0.9 & Q_dataset <= 1.1;

% Allow only finite controls within the prescribed envelope-amplitude bounds.
theta_valid = ...
    all(isfinite(D.theta_all), 1) & ...
    all(D.theta_all >= 0 & D.theta_all <= 1, 1);

% Select physically matching, successful, valid samples with positive energy.
eligible = find( ...
    same_physics & success_dataset & theta_valid & ...
    isfinite(E_dataset) & E_dataset > 0);

if isempty(eligible)
    error('No valid successful waveform at the specified physical conditions.');
end

% Choose the successful waveform with the smallest stored energy, then
% reconstruct its actual LLG envelope for the energy comparison.
[~, position] = min(E_dataset(eligible));
dataset_index = eligible(position);

theta_dataset = double(D.theta_all(:, dataset_index));

pulse_dataset = make_pulse(theta_dataset, pc);

t_dataset = double(pulse_dataset.t(:));
A_dataset = double(pulse_dataset.A_t(:));

% Calculate accumulated U(t) = E0^2*integral_0^t A(t')^2 dt'.
% The value at T is the integrated pulse-energy measure.
U_dataset_curve = pc.E0^2 * ...
    cumtrapz(t_dataset, A_dataset.^2);

U_dataset = U_dataset_curve(end);

fprintf('Lowest-energy successful dataset sample: %d\n', dataset_index);
fprintf('Recorded Q_mean_all: %.6f\n', Q_dataset(dataset_index));
fprintf('Recomputed energy: %.6f (GV/m)^2 ps\n', U_dataset);

%% Verify the dataset reference by LLG

fprintf('\nVerifying the lowest-energy successful dataset waveform...\n');

% Re-run the lowest-energy dataset waveform under the same LLG settings
% used to test the Gaussian, ensuring it still meets the success criterion.
[q_reference, qw_reference, qs_reference] = ...
    simulate_metrics(theta_dataset, S);

if ~(q_reference >= 0.9 && q_reference <= 1.1)
    error(['Verification failed under the current simulation settings; Q_mean_last=%.6f.' ...
        'Check the dataset and simulation settings before continuing.'], q_reference);
end

% Keep the verified reference's controls, energy, and measured charge
% statistics so the comparison can be reproduced from a saved record.
reference = struct();
reference.dataset_file = dataset_file;
reference.dataset_index = dataset_index;
reference.theta = theta_dataset;
reference.energy = U_dataset;
reference.Q_mean = q_reference;
reference.Q_window = qw_reference;
reference.Q_std = qs_reference;

fprintf('Verification passed; Q_mean_last = %.6f.\n', q_reference);

%% Construct the fixed Gaussian control shape

T = pc.T_pulse;
tc = S.gaussian_center;
sigma = S.gaussian_sigma;

% The Gaussian is parameterized using the same control-point grid as the
% other waveforms rather than sampling a different class of pulse envelopes.
control_t = linspace(0, T, pc.K).';

% Evaluate exp(-(t-tc)^2/(2*sigma^2)) at the control times.
g_control = exp(-0.5*((control_t - tc)/sigma).^2);

% Subtract the endpoint amplitude, truncate negative values, and impose zero
% at both pulse boundaries so the Gaussian follows the same constraints.
g_control = g_control - g_control(1);
g_control = max(g_control, 0);

g_control(1) = 0;
g_control(end) = 0;

% Normalize the maximum control amplitude to one. The later scale factor
% then spans the allowed range from zero to one.
g_control = g_control/max(g_control);

% Remove the two fixed endpoints to obtain the adjustable control vector.
theta_template = g_control(2:end-1);

pulse_template = make_pulse(theta_template, pc);

t_template = double(pulse_template.t(:));
A_template = double(pulse_template.A_t(:));

% Compute the energy for unit template amplitude. Energy at amplitude a
% is a^2 times this value, because the envelope scales linearly with a.
S.template_energy = pc.E0^2 * ...
    trapz(t_template, A_template.^2);

fprintf('\nFixed Gaussian settings:\n');
fprintf('Center: %.6f ps\n', tc);
fprintf('Gaussian standard deviation: %.6f ps\n', sigma);
fprintf('Pulse window: %.6f ps\n', T);
fprintf('Searching amplitude only; center and width remain fixed.\n');

%% Start or reuse a parallel pool

% Use an existing parallel pool or start one when the toolbox is available;
% otherwise execute the independent simulations sequentially.
S.parallel_active = false;

if S.use_parallel && license('test', 'Distrib_Computing_Toolbox')

    pool = gcp('nocreate');

    if isempty(pool)
        pool = parpool('Processes', S.workers);
    end

    % Make the shared simulation and envelope functions available to workers.
    helper_names = { ...
        'simulate_one.m', ...
        'generate_pulse.m', ...
        'pulse_config.m', ...
        'pchip_dlarray.m', ...
        'check_skyrmion.m'};

    helper_files = cellfun( ...
        @(name) fullfile(pipeline_dir, name), ...
        helper_names, 'UniformOutput', false);

    addAttachedFiles(pool, helper_files);

    S.parallel_active = true;

    fprintf('Parallel pool: %d workers.\n', pool.NumWorkers);
else
    fprintf('Using serial simulations.\n');
end

%% Initialize the search record

% Reserve one record per evaluated Gaussian amplitude. A stage of zero
% identifies the coarse scan; positive stages identify refinement rounds.
search = struct();
search.amplitude = zeros(1, 0);
search.theta = zeros(pc.K-2, 0);
search.energy = zeros(1, 0);
search.Q_mean = zeros(1, 0);
search.Q_window = zeros(1, 0);
search.Q_std = zeros(1, 0);
search.labels = zeros(1, 0);
search.stage = zeros(1, 0);

% Save the initial settings and verified dataset reference before the scan.
save_progress(search, S, reference);

%% Coarse amplitude scan from 0.02 to 1

% Generate the increasing coarse amplitude grid. evaluate_amplitudes stops
% proposing values above a known successful amplitude, between batches.
amplitudes = S.coarse_step:S.coarse_step:1;

fprintf('\nStarting the coarse amplitude scan; step %.6f.\n', S.coarse_step);

search = evaluate_amplitudes( ...
    amplitudes, theta_template, search, S, reference, 0);

% The refinement requires at least one physically verified success.
success_ids = find(search.labels == 1);

if isempty(success_ids)
    error(['No successful Gaussian found within the allowed amplitude range.' ...
        'Completed simulations have been saved to: %s'], S.checkpoint_file);
end

%% Refine the lowest sampled successful amplitude interval

current_step = S.coarse_step;

for stage = 1:S.refinement_rounds

    % Find the smallest sampled successful amplitude and refine the interval
    % immediately below it. This is a sampled search, not a guarantee of global optimality.
    success_ids = find(search.labels == 1);
    best_amplitude = min(search.amplitude(success_ids));

    lower_amplitude = max(0, best_amplitude - current_step);

    % Subdivide the interval into equally spaced trial amplitudes; exclude zero.
    amplitudes = linspace( ...
        lower_amplitude, best_amplitude, ...
        S.refinement_divisions + 1);

    amplitudes = amplitudes(amplitudes > 0);

    fprintf('\nAmplitude refinement round %d/%d.\n', ...
        stage, S.refinement_rounds);
    fprintf('Scan range: %.8f to %.8f.\n', ...
        lower_amplitude, best_amplitude);

    search = evaluate_amplitudes( ...
        amplitudes, theta_template, search, S, reference, stage);

    % Use the finer increment in the next refinement round.
    current_step = current_step/S.refinement_divisions;
end

%% Select the verified Gaussian reference

success_ids = find(search.labels == 1);

% Select the successful Gaussian with the smallest energy. Energy scales
% quadratically with amplitude for this fixed-shape template.
[~, position] = min(search.energy(success_ids));
gaussian_best_id = success_ids(position);

best_gaussian_amplitude = search.amplitude(gaussian_best_id);
theta_gaussian = search.theta(:, gaussian_best_id);

pulse_gaussian = make_pulse(theta_gaussian, pc);

t_gaussian = double(pulse_gaussian.t(:));
A_gaussian = double(pulse_gaussian.A_t(:));

% Reconstruct the best Gaussian's accumulated energy on its own time grid.
U_gaussian_curve = pc.E0^2 * ...
    cumtrapz(t_gaussian, A_gaussian.^2);

U_gaussian = U_gaussian_curve(end);

% Express the energy saving as a percentage of the Gaussian reference.
reduction_percent = ...
    100*(U_gaussian - U_dataset)/U_gaussian;

fprintf('\n=============== Final comparison ===============\n');
fprintf('Dataset waveform energy: %.6f (GV/m)^2 ps\n', U_dataset);
fprintf('Gaussian reference energy: %.6f (GV/m)^2 ps\n', U_gaussian);
fprintf('Energy reduction relative to Gaussian: %.3f%%\n', reduction_percent);
fprintf('Lowest verified successful Gaussian amplitude: %.8f\n', best_gaussian_amplitude);
fprintf('Final amplitude refinement step: %.8f\n', current_step);
fprintf('Gaussian Q_mean_last: %.6f\n', ...
    search.Q_mean(gaussian_best_id));
fprintf('Gaussian LLG simulations: %d\n', numel(search.labels));
fprintf('Search record: %s\n', S.checkpoint_file);
fprintf('New simulation data: %s\n', S.new_data_file);

% The remaining main-script sections display the actual envelopes and
% accumulated energy curves without independently normalizing their peaks.
%% Shared figure settings

font_name = 'Times New Roman';
font_size = 17;

color_dataset = [0.12, 0.34, 0.56];
color_gaussian = [0.84, 0.39, 0.16];
color_axis = [0.20, 0.22, 0.25];
color_grid = [0.88, 0.90, 0.92];

%% Compare envelope amplitudes

fig_envelopes = figure( ...
    'Color', 'w', ...
    'Units', 'centimeters', ...
    'Position', [2, 3, 20, 13], ...
    'Renderer', 'painters', ...
    'Name', 'Envelope comparison', ...
    'NumberTitle', 'off');

ax_envelopes = axes(fig_envelopes, ...
    'Position', [0.15, 0.20, 0.81, 0.66]);

hold(ax_envelopes, 'on');

h_dataset = plot(ax_envelopes, t_dataset, A_dataset, ...
    '-', ...
    'Color', color_dataset, ...
    'LineWidth', 2.1);

h_gaussian = plot(ax_envelopes, t_gaussian, A_gaussian, ...
    '--', ...
    'Color', color_gaussian, ...
    'LineWidth', 2.1);

style_axes(ax_envelopes, ...
    font_name, font_size, color_axis, color_grid);

xlim(ax_envelopes, [0, T]);
ylim(ax_envelopes, [0, 1.10*max([A_dataset; A_gaussian])]);

xlabel(ax_envelopes, '$t\;(\mathrm{ps})$', ...
    'Interpreter', 'latex', ...
    'FontSize', font_size);

ylabel(ax_envelopes, '$A(t)$', ...
    'Interpreter', 'latex', ...
    'FontSize', font_size);

lgd = legend(ax_envelopes, [h_dataset, h_gaussian], ...
    {'Dataset minimum', 'Gaussian reference'}, ...
    'Location', 'northoutside', ...
    'Orientation', 'horizontal', ...
    'Box', 'off');

set(lgd, ...
    'FontName', font_name, ...
    'FontSize', font_size);

%% Compare accumulated energies
% Accumulated-energy curves use the same physical energy measure as the
% comparison above, allowing their time dependence to be inspected.

fig_energy = figure( ...
    'Color', 'w', ...
    'Units', 'centimeters', ...
    'Position', [5, 4, 20, 13], ...
    'Renderer', 'painters', ...
    'Name', 'Accumulated energy comparison', ...
    'NumberTitle', 'off');

ax_energy = axes(fig_energy, ...
    'Position', [0.15, 0.20, 0.81, 0.66]);

hold(ax_energy, 'on');

h_dataset_U = plot(ax_energy, t_dataset, U_dataset_curve, ...
    '-', ...
    'Color', color_dataset, ...
    'LineWidth', 2.1);

h_gaussian_U = plot(ax_energy, t_gaussian, U_gaussian_curve, ...
    '--', ...
    'Color', color_gaussian, ...
    'LineWidth', 2.1);

plot(ax_energy, T, U_dataset, 'o', ...
    'MarkerSize', 7, ...
    'MarkerFaceColor', color_dataset, ...
    'MarkerEdgeColor', 'w', ...
    'HandleVisibility', 'off', ...
    'Clipping', 'off');

plot(ax_energy, T, U_gaussian, 's', ...
    'MarkerSize', 7, ...
    'MarkerFaceColor', color_gaussian, ...
    'MarkerEdgeColor', 'w', ...
    'HandleVisibility', 'off', ...
    'Clipping', 'off');

style_axes(ax_energy, ...
    font_name, font_size, color_axis, color_grid);

xlim(ax_energy, [0, T]);
ylim(ax_energy, [0, 1.12*max(U_dataset, U_gaussian)]);

ax_energy.YAxis.Exponent = 0;

xlabel(ax_energy, '$t\;(\mathrm{ps})$', ...
    'Interpreter', 'latex', ...
    'FontSize', font_size);

ylabel(ax_energy, '$U(t)\;[(\mathrm{GV/m})^2\,\mathrm{ps}]$', ...
    'Interpreter', 'latex', ...
    'FontSize', font_size);

lgd = legend(ax_energy, [h_dataset_U, h_gaussian_U], ...
    {'Dataset minimum', 'Gaussian reference'}, ...
    'Location', 'northoutside', ...
    'Orientation', 'horizontal', ...
    'Box', 'off');

set(lgd, ...
    'FontName', font_name, ...
    'FontSize', font_size);

text(ax_energy, 0.05, 0.90, ...
    sprintf('Dataset: %.2f', U_dataset), ...
    'Units', 'normalized', ...
    'FontName', font_name, ...
    'FontSize', font_size, ...
    'Color', color_dataset, ...
    'Interpreter', 'none');

text(ax_energy, 0.05, 0.79, ...
    sprintf('Gaussian: %.2f', U_gaussian), ...
    'Units', 'normalized', ...
    'FontName', font_name, ...
    'FontSize', font_size, ...
    'Color', color_gaussian, ...
    'Interpreter', 'none');

delta_label = ['$\Delta_U=' ...
    num2str(reduction_percent, '%.2f') '\%$'];

text(ax_energy, 0.05, 0.68, delta_label, ...
    'Units', 'normalized', ...
    'Interpreter', 'latex', ...
    'FontSize', font_size, ...
    'Color', color_axis);

drawnow;

%% Optional figure export

%% Local functions

function pulse = make_pulse(theta, pc)
% Generate a waveform using the shared pulse configuration.
    pulse = generate_pulse(theta, ...
        'f_c', pc.f_c, ...
        'T', pc.T_pulse, ...
        'Nt', pc.Nt_pulse, ...
        'K', pc.K, ...
        'E0', pc.E0);
end

function [qm, qw, qs] = simulate_metrics(theta, S)
% Run LLG and return post-pulse and end-of-pulse charge summaries.
    % Return the three measured quantities: post-pulse Q mean (qm),
    % final-pulse Q mean (qw), and post-pulse Q standard deviation (qs).
    r = simulate_one(theta, ...
        'mode', 'fast', ...
        't_max', S.t_max, ...
        'dt', S.dt, ...
        'save_interval', S.save_interval, ...
        'grid_num', S.grid_num, ...
        'q_window_ps', S.q_window_ps, ...
        'beam_waist', S.beam_waist, ...
        'verbose', false);

    qm = double(r.Q_mean_last);
    qw = double(r.Q_mean_window);
    qs = double(r.Q_std_last);
end

function search = evaluate_amplitudes( ...
        amplitudes, theta_template, search, S, reference, stage)
% Simulate ordered Gaussian amplitudes, stop above the first sampled success, and save completed results.

    % Remove amplitudes outside the allowed range and repeated trial values.
    amplitudes = amplitudes(:)';
    amplitudes = amplitudes(amplitudes > 0 & amplitudes <= 1);
    amplitudes = unique(amplitudes);

    % Skip already evaluated amplitudes, using a small rounding tolerance
    % when comparing floating-point values.
    if ~isempty(search.amplitude)
        already_done = ismember( ...
            round(amplitudes/1e-12), ...
            round(search.amplitude/1e-12));

        amplitudes = amplitudes(~already_done);
    end

    % Process the remaining trial amplitudes in ascending order.
    amplitudes = sort(amplitudes);

    while ~isempty(amplitudes)

        % Once a sampled success exists, tests above its amplitude cannot lower
        % the best sampled energy; remove them before taking the next batch.
        success_ids = find(search.labels == 1);

        if ~isempty(success_ids)
            best_amplitude = min(search.amplitude(success_ids));
            amplitudes = amplitudes(amplitudes < best_amplitude);
        end

        if isempty(amplitudes)
            break;
        end

        % Take the next group of amplitudes and construct one control column per
        % trial by scaling the normalized template.
        n_take = min(S.batch_size, numel(amplitudes));
        selected_amplitudes = amplitudes(1:n_take);
        amplitudes(1:n_take) = [];

        batch_theta = theta_template*selected_amplitudes;

        % Allocate charge summaries for each trial so they retain the batch order.
        qm = zeros(1, n_take);
        qw = zeros(1, n_take);
        qs = zeros(1, n_take);

        batch_clock = tic;

        % Each Gaussian is evaluated by the same real LLG simulation. The only
        % parallelized operation is the independent dynamics calculation.
        if S.parallel_active
            parfor k = 1:n_take
                [qm(k), qw(k), qs(k)] = ...
                    simulate_metrics(batch_theta(:,k), S);
            end
        else
            for k = 1:n_take
                [qm(k), qw(k), qs(k)] = ...
                    simulate_metrics(batch_theta(:,k), S);
            end
        end

        % Use the measured post-pulse Q criterion to label the trial, and compute
        % its energy using the quadratic amplitude dependence of the template.
        labels = qm >= 0.9 & qm <= 1.1;

        energies = S.template_energy*selected_amplitudes.^2;

        % Append the completed batch in its original order, including failures.
        search.amplitude = [search.amplitude, selected_amplitudes];
        search.theta = [search.theta, batch_theta];
        search.energy = [search.energy, energies];
        search.Q_mean = [search.Q_mean, qm];
        search.Q_window = [search.Q_window, qw];
        search.Q_std = [search.Q_std, qs];
        search.labels = [search.labels, double(labels)];
        search.stage = [search.stage, stage*ones(1,n_take)];

        % Write the updated record after every completed batch.
        save_progress(search, S, reference);

        for k = 1:n_take
            fprintf('  Amplitude %.8f | U %.6f | Q %.6f | success %d\n', ...
                selected_amplitudes(k), energies(k), qm(k), labels(k));
        end

        fprintf(['Stage %d: batch %d simulations in %.1f s;' ...
            ' total %d real simulations; results saved.\n'], ...
            stage, n_take, toc(batch_clock), numel(search.labels));
    end
end

function save_progress(search, S, reference)

    % The checkpoint contains the complete scan, settings, and dataset reference.
    % It can be used to reconstruct comparison figures without new simulations.
    checkpoint = struct();
    checkpoint.search = search;
    checkpoint.settings = S;
    checkpoint.dataset_reference = reference;

    atomic_save(S.checkpoint_file, checkpoint);

    % The second MAT file stores the same completed LLG outcomes in the common
    % per-sample format. None of these new records is assigned to the test pool.
    N = numel(search.labels);

    data = struct();
    data.theta_all = search.theta;
    data.labels = search.labels;
    data.E_all = search.energy;
    data.Q_mean_all = search.Q_mean;
    data.Q_std_all = search.Q_std;
    data.Q_mean_window_all = search.Q_window;
    data.is_test = false(1, N);

    % Record the physical parameters of every newly evaluated waveform.
    data.timewindow_all = repmat(S.pc.T_pulse, 1, N);
    data.beam_waist_all = repmat(S.beam_waist, 1, N);
    data.frequency_all = repmat(S.pc.f_c, 1, N);
    data.E_0_all = repmat(S.pc.E0, 1, N);

    data.energy_metric = 'E0^2_integral_A2';
    data.pc = S.pc;

    % Save numerical conditions and observation-window metadata with the data.
    data.t_max = S.t_max;
    data.dt = S.dt;
    data.save_interval = S.save_interval;
    data.grid_num = S.grid_num;
    data.q_window_ps = S.q_window_ps;

    data.N_samples = N;
    data.N_train = N;
    data.N_test = 0;
    data.N_test_samples = 0;

    atomic_save(S.new_data_file, data);
end

function atomic_save(file_name, payload)

    % Write to a temporary MAT file before replacing the output file, reducing
    % the chance of leaving an incomplete saved record.
    temporary_file = [file_name '.tmp.mat'];

    save(temporary_file, '-struct', 'payload', '-v7.3');

    [ok, message] = movefile(temporary_file, file_name, 'f');

    if ~ok
        error('Save failed: %s', message);
    end
end

function style_axes(ax, font_name, font_size, color_axis, color_grid)
% Apply shared visual styling without altering plotted data.

    % Set typography, axis bounds styling and grids consistently across panels.
    set(ax, ...
        'FontName', font_name, ...
        'FontSize', font_size, ...
        'LineWidth', 1.0, ...
        'TickDir', 'out', ...
        'TickLength', [0.012, 0.012], ...
        'XColor', color_axis, ...
        'YColor', color_axis, ...
        'Box', 'off', ...
        'Layer', 'top', ...
        'XMinorTick', 'off', ...
        'YMinorTick', 'off');

    ax.YGrid = 'on';
    ax.XGrid = 'off';
    ax.GridColor = color_grid;
    ax.GridAlpha = 1;
end
