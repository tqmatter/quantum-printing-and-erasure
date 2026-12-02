%% optimize_pulse.m
% Search near verified successful waveforms using the trained CNN.
% Candidates must have CNN score p > 0.9 before real LLG verification.
% Post-pulse Q in [0.9,1.1] determines success.
% Q_mean_window measures how far skyrmion formation has progressed
% during the final part of the pulse.
% Successful waveforms with larger Q_mean_window values are considered
% to have more potential for further energy reduction, while those
% with values close to zero are excluded from further optimization.
% Every completed LLG simulation is saved. The objective is the integrated
% squared envelope multiplied by E0^2, with fixed optical factors omitted.

%% Pulse-shape optimization

clc;

%% Portable input and output paths
% Locate the release directory independently of the MATLAB current folder.
here = fileparts(mfilename('fullpath'));

pipeline_dir = here;

addpath(pipeline_dir);

% Keep newly simulated records and search logs outside the supplied references.
result_dir = fullfile(here, 'results', 'optimization');
if ~exist(result_dir, 'dir')
    mkdir(result_dir);
end

model_file = fullfile(pipeline_dir, 'reference', 'surrogate_classifier.mat');
dataset_file = fullfile(pipeline_dir, 'dataset_real.mat');

%% Search settings

% Use the fixed beam waist (mm) of the paper's writing task.
beam_waist_mm = 1.0;

% Require a CNN score above 0.90 before spending time on an LLG simulation.
% The score reflects the classifier's prediction; physical success is measured by Q.
cnn_min_score = 0.90;

% Require measured Q_mean_window above this value for a successful pulse to
% serve as a starting point for further perturbations. This measured charge is
% a search heuristic rather than a guarantee of future writing success.
Q_window_min_to_continue = 0.10;

% Restrict the search to energies no more than 1.01 times the current
% lowest verified energy.
energy_limit_ratio = 1.01;

% Control the number of starting waveforms, random perturbations per seed,
% LLG evaluations per round, and maximum number of rounds.
seeds_per_round = 30;

proposals_per_seed = 80;

real_tests_per_round = 40;

max_rounds = 20;

% The mutation size determines the typical magnitude of random
% changes to the control amplitudes theta.
% If a search round does not sufficiently reduce the lowest
% verified energy, decrease the perturbation size to explore
% smaller modifications of the pulse shape.
initial_mutation_size = 0.020;
minimum_mutation_size = 0.003;
mutation_decay = 0.80;

% Stop after repeated rounds without a sufficient relative decrease in the
% best verified energy. Very similar theta vectors are also excluded.
stop_after_no_improvement = 4;

minimum_energy_drop_fraction = 1e-4;

duplicate_theta_distance = 0.025;

% Fix the random stream so proposal generation is repeatable.
rng(20261028, 'twister');

%% Load the model, data, and pulse configuration
M = load(model_file);
D = load(dataset_file);
pc = pulse_config();

% Check the saved network's input representation and energy identifier
% before feeding it new waveforms.
if M.model_input_version ~= 3
    error('This script requires model input version 3.');
end

if ~strcmp(M.energy_metric, 'E0^2_integral_A2')
    error('The model energy definition is incompatible with this script.');
end

% Store the fixed physical descriptors in the same order used during
% classifier training: ps, mm, THz and GV/m.
physical = struct();
physical.timewindow = pc.T_pulse;
physical.beam_waist = beam_waist_mm;
physical.frequency = pc.f_c;
physical.E0 = pc.E0;

% Reuse the LLG discretization and charge window saved with the dataset.
sim = struct();
sim.t_max = double(D.t_max);
sim.dt = double(D.dt);
sim.save_interval = double(D.save_interval);
sim.grid_num = double(D.grid_num);
sim.q_window_ps = double(D.q_window_ps);
sim.beam_waist = beam_waist_mm;

%% Select verified successful starting waveforms

% Restrict the starting pool to the same physical conditions as the desired
% writing pulse.
same_physics = ...
    abs(double(D.timewindow_all(:)') - physical.timewindow) < 1e-9 & ...
    abs(double(D.beam_waist_all(:)') - physical.beam_waist) < 1e-9 & ...
    abs(double(D.frequency_all(:)') - physical.frequency) < 1e-9 & ...
    abs(double(D.E_0_all(:)') - physical.E0) < 1e-9;

% A stored post-pulse Q in [0.9,1.1] is a verified successful response.
success_in_dataset = ...
    double(D.Q_mean_all(:)') >= 0.9 & ...
    double(D.Q_mean_all(:)') <= 1.1;

% Exclude held-out test samples. Extract the separate charge diagnostic
% averaged at the end of the pulse rather than after it.
not_test_data = ~logical(D.is_test(:)');
q_window_dataset = double(D.Q_mean_window_all(:)');

% Only verified non-test successes with a sufficient measured end-of-pulse diagnostic are eligible.
usable_seed = same_physics & ...
    success_in_dataset & ...
    not_test_data & ...
    isfinite(q_window_dataset) & ...
    q_window_dataset > Q_window_min_to_continue;

% Collect the eligible controls and their associated charge summaries.
active_theta = double(D.theta_all(:, usable_seed));
active_q_window = q_window_dataset(usable_seed);
active_q_mean = double(D.Q_mean_all(usable_seed));

if isempty(active_theta)
    error(['No eligible successful starting waveforms: Q_mean_all must lie in [0.9,1.1],' ...
        'and Q_mean_window must exceed %.3f.'], Q_window_min_to_continue);
end

if any(active_theta(:) < 0) || any(active_theta(:) > 1)
    error('Starting theta contains values outside [0,1].');
end

% Recompute the objective from the individual waveform for each eligible
% starting point. Here it is E0^2*trapz(t,A(t)^2).
active_field_energy = zeros(1, size(active_theta, 2));
for k = 1:size(active_theta, 2)
    active_field_energy(k) = actual_field_energy(active_theta(:, k), pc);
end

% Initialize the lowest verified energy from the eligible dataset pool,
% along with its waveform and measured charge diagnostics.
[initial_best_energy, best_index] = min(active_field_energy);
best_field_energy = initial_best_energy;
best_theta = active_theta(:, best_index);
best_Q_mean_all = active_q_mean(best_index);
best_Q_mean_window = active_q_window(best_index);

%% Initialize new simulation records
% Use a unique run timestamp so separate searches save distinct records.
run_id = datestr(now, 'yyyymmdd_HHMMSS');

dataset_output_file = fullfile(result_dir, ...
    ['optimization_dataset_' run_id '.mat']);
log_output_file = fullfile(result_dir, ...
    ['optimization_log_' run_id '.mat']);

% The new dataset includes every completed LLG simulation, including failed
% ones, in a format suitable for later dataset preparation.
new_theta = zeros(pc.n_free, 0);
new_A = zeros(pc.Nt_pulse, 0);
new_E_envelope = zeros(1, 0);
new_Q_mean_all = zeros(1, 0);
new_Q_mean_window = zeros(1, 0);
new_labels = zeros(1, 0);

% The log stores search-specific information: physical objective, CNN input
% energy, network score, round, and the parent waveform's Q_mean_window.
log_theta = zeros(pc.n_free, 0);
log_field_energy = zeros(1, 0);
log_envelope_energy = zeros(1, 0);
log_cnn_score = zeros(1, 0);
log_Q_mean_all = zeros(1, 0);
log_Q_mean_window = zeros(1, 0);
log_success = false(1, 0);
log_round = zeros(1, 0);
log_parent_Q_window = zeros(1, 0);

% Initialize the real-simulation count, stagnation counter, and perturbation
% scale before generating any candidates.
total_real_simulations = 0;
no_improvement_rounds = 0;
mutation_size = initial_mutation_size;

fprintf('Eligible successful starting waveforms: %d.\n', ...
    size(active_theta, 2));
fprintf('Starting criteria: Q_mean_all in [0.9,1.1]; Q_mean_window > %.3f.\n', ...
    Q_window_min_to_continue);
fprintf('Initial minimum verified pulse energy: %.6f (GV/m)^2 ps.\n', ...
    initial_best_energy);
fprintf('Candidate energy limit: %.2f times the current verified minimum.\n', ...
    energy_limit_ratio);
fprintf('CNN selection criterion: p > %.2f.\n', cnn_min_score);
fprintf('New simulation data: \n%s\n', dataset_output_file);
fprintf('Optimization log: \n%s\n', log_output_file);

%% Iterative candidate search and LLG verification
for round_number = 1:max_rounds

    if isempty(active_theta)
        fprintf('\nNo starting waveform meets the Q_mean_window criterion; stopping.\n');
        break;
    end

    % Update the search energy limit from the current verified successful minimum.
    energy_limit = best_field_energy * energy_limit_ratio;

    % Select starting waveforms close to the best energy while maintaining
    % separation among their control vectors.
    seed_indices = select_seed_indices( ...
        active_theta, active_field_energy, best_theta, ...
        seeds_per_round, energy_limit);

    if isempty(seed_indices)
        fprintf('No starting waveform lies within the energy limit; stopping.\n');
        break;
    end

    fprintf('\nRound %d: %d starting waveforms; theta mutation size %.4f.\n', ...
        round_number, numel(seed_indices), mutation_size);
    fprintf('Current minimum verified pulse energy: %.6f.\n', best_field_energy);
    fprintf('Candidate energy limit for this round: %.6f.\n', energy_limit);

    % Create temporary arrays for candidates passing this round's filters.
    candidate_theta = zeros(pc.n_free, 0);
    candidate_parent_q_window = zeros(1, 0);
    candidate_cnn_score = zeros(1, 0);
    candidate_envelope_energy = zeros(1, 0);
    candidate_field_energy = zeros(1, 0);

    %% Generate candidates and apply CNN screening
    for s = 1:numel(seed_indices)
        seed_index = seed_indices(s);

        % A seed carries its control vector, measured end-of-pulse Q, and verified
        % objective. Only eligible low-energy seeds are perturbed.
        theta_seed = active_theta(:, seed_index);
        q_window_seed = active_q_window(seed_index);
        field_energy_seed = active_field_energy(seed_index);

        if q_window_seed <= Q_window_min_to_continue
            continue;
        end

        if field_energy_seed > energy_limit
            continue;
        end

        % Random mutations explore nearby waveforms, with every control clipped
        % to the physical amplitude interval [0,1].
        theta_trials = make_theta_trials( ...
            theta_seed, proposals_per_seed, mutation_size);

        for j = 1:size(theta_trials, 2)
            theta_try = theta_trials(:, j);

            % Compute the candidate objective first so obviously unsuitable energies
            % can be rejected before CNN inference.
            E_field_try = actual_field_energy(theta_try, pc);

            % Require the candidate to reduce energy relative to its own successful starting waveform.
            if E_field_try >= field_energy_seed
                continue;
            end

            % Apply the global energy ceiling in addition to the parent-energy decrease.
            if E_field_try > energy_limit
                continue;
            end

            % Reconstruct the envelope in the representation used for CNN inference.
            % The objective and CNN-input energy are tracked separately because the
            % single-waveform and MATLAB PCHIP interpolation paths differ.
            [A_training, E_envelope_try] = ...
                training_wave_and_energy(theta_try, pc);

            % Obtain the success score using the saved preprocessing and network.
            p_try = cnn_score(A_training, E_envelope_try, M, physical);

            % The CNN screen is strict: a score equal to 0.9 is not accepted.
            if p_try <= cnn_min_score
                continue;
            end

            % Reject nearly duplicate controls among the current candidates and
            % previously simulated proposals, avoiding redundant LLG calculations.
            previous_theta = [candidate_theta, log_theta];
            if is_duplicate_theta(theta_try, previous_theta, ...
                    duplicate_theta_distance)
                continue;
            end

            % Store each screened candidate with both energies, CNN score, and its
            % parent's measured charge diagnostic.
            candidate_theta(:, end + 1) = theta_try; 
            candidate_parent_q_window(end + 1) = q_window_seed; 
            candidate_cnn_score(end + 1) = p_try; 
            candidate_envelope_energy(end + 1) = E_envelope_try; 
            candidate_field_energy(end + 1) = E_field_try; 
        end
    end

    % If no candidate survives screening, count the round as non-improving
    % and decrease the perturbation scale before trying again.
    if isempty(candidate_theta)
        fprintf('No candidates satisfy the energy limit, energy reduction, and CNN threshold.\n');

        no_improvement_rounds = no_improvement_rounds + 1;
        mutation_size = max(minimum_mutation_size, ...
            mutation_size * mutation_decay);

        if no_improvement_rounds >= stop_after_no_improvement
            fprintf('No new minimum for %d consecutive rounds; stopping.\n', ...
                no_improvement_rounds);
            break;
        end
        continue;
    end

    %% Prioritize lower-energy candidates
    % Prioritize the smallest calculated objective among the screened candidates.
    % Run at most real_tests_per_round of these in the current round.
    [~, candidate_order] = sort(candidate_field_energy, 'ascend');
    candidate_order = candidate_order(1:min( ...
        real_tests_per_round, numel(candidate_order)));

    fprintf('CNN-selected candidates: %d; real simulations this round: %d.\n', ...
    size(candidate_theta, 2), numel(candidate_order));

    % Record the best energy before this round to measure its improvement.
    energy_at_round_start = best_field_energy;

    % Collect successful new waveforms eligible to become additional seeds.
    next_theta = zeros(pc.n_free, 0);
    next_q_window = zeros(1, 0);
    next_field_energy = zeros(1, 0);
    next_q_mean = zeros(1, 0);

    %% Run real LLG simulations
    for j = 1:numel(candidate_order)
        index = candidate_order(j);
        theta_try = candidate_theta(:, index);

        E_field_try = candidate_field_energy(index);
        E_envelope_try = candidate_envelope_energy(index);
        p_try = candidate_cnn_score(index);
        parent_q_window = candidate_parent_q_window(index);

        % Run the same LLG dynamics used to label the training data. Fast mode
        % returns measured charge summaries without full field histories.
        result = simulate_one(theta_try, ...
            'mode', 'fast', ...
            't_max', sim.t_max, ...
            'dt', sim.dt, ...
            'save_interval', sim.save_interval, ...
            'grid_num', sim.grid_num, ...
            'q_window_ps', sim.q_window_ps, ...
            'beam_waist', sim.beam_waist, ...
            'verbose', false);

        total_real_simulations = total_real_simulations + 1;

        % The post-pulse mean determines actual success. The end-of-pulse mean
        % is used separately to decide whether further search from this pulse is useful.
        Q_mean_all_try = double(result.Q_mean_last);
        Q_mean_window_try = double(result.Q_mean_window);

        success_try = Q_mean_all_try >= 0.9 && Q_mean_all_try <= 1.1;

        % Reconstruct the actual simulated envelope for inclusion in the new dataset.
        pulse = generate_pulse(theta_try, ...
            'f_c', pc.f_c, ...
            'T', pc.T_pulse, ...
            'Nt', pc.Nt_pulse, ...
            'K', pc.K, ...
            'E0', pc.E0);
        A_saved = double(pulse.A_t(:));

        % Store the controls, waveform, CNN energy, measured charges, and true label
        % of every real simulation regardless of outcome.
        new_theta(:, end + 1) = theta_try; 
        new_A(:, end + 1) = A_saved; 
        new_E_envelope(end + 1) = E_envelope_try; 
        new_Q_mean_all(end + 1) = Q_mean_all_try; 
        new_Q_mean_window(end + 1) = Q_mean_window_try; 
        new_labels(end + 1) = double(success_try);

        % Also keep the additional search attributes needed to inspect the decisions.
        log_theta(:, end + 1) = theta_try; 
        log_field_energy(end + 1) = E_field_try; 
        log_envelope_energy(end + 1) = E_envelope_try; 
        log_cnn_score(end + 1) = p_try; 
        log_Q_mean_all(end + 1) = Q_mean_all_try; 
        log_Q_mean_window(end + 1) = Q_mean_window_try; 
        log_success(end + 1) = success_try; 
        log_round(end + 1) = round_number; 
        log_parent_Q_window(end + 1) = parent_q_window; 

        fprintf(['  Simulation %d: pulse energy %.6f; CNN %.3f;' ...
            ' Q_mean_all %.4f; Q_mean_window %.4f; success %d.'], ...
            total_real_simulations, E_field_try, p_try, ...
            Q_mean_all_try, Q_mean_window_try, success_try);

        % Only a real LLG success can update the best energy or enter the starting-waveform pool.
        if success_try

            % An improvement is accepted only after the real dynamics verify Q near one.
            % The CNN score alone never updates the best verified energy.
            if E_field_try < best_field_energy
                best_field_energy = E_field_try;
                best_theta = theta_try;
                best_Q_mean_all = Q_mean_all_try;
                best_Q_mean_window = Q_mean_window_try;
                fprintf(' New minimum verified successful energy.');
            end

            % A verified success may still be excluded as a future seed if its measured
            % end-of-pulse charge is too small.
            if Q_mean_window_try > Q_window_min_to_continue
                next_theta(:, end + 1) = theta_try; 
                next_q_window(end + 1) = Q_mean_window_try; 
                next_field_energy(end + 1) = E_field_try; 
                next_q_mean(end + 1) = Q_mean_all_try; 
            else
                fprintf(' Q_mean_window is close to zero; not retained as a starting waveform.');
            end
        else
            fprintf(' Real simulation failed; not retained as a starting waveform.');
        end

        fprintf('\n');

        % Persist completed real outcomes, including failures, for later explicit merging.
        save_dataset_file(dataset_output_file, ...
            new_theta, new_A, new_E_envelope, ...
            new_Q_mean_all, new_Q_mean_window, new_labels, ...
            physical, sim);

        save_log_file(log_output_file, ...
            log_theta, log_field_energy, log_envelope_energy, ...
            log_cnn_score, log_Q_mean_all, log_Q_mean_window, ...
            log_success, log_round, log_parent_Q_window, ...
            Q_window_min_to_continue, cnn_min_score, energy_limit_ratio, ...
            best_theta, best_field_energy, ...
            best_Q_mean_all, best_Q_mean_window, ...
            initial_best_energy, total_real_simulations);
    end

    %% Add eligible successful starting waveforms
    if ~isempty(next_theta)
        % Add newly eligible successes to the starting pool without discarding the
        % existing successful candidates.
        active_theta = [active_theta, next_theta]; 
        active_q_window = [active_q_window, next_q_window]; 
        active_field_energy = [active_field_energy, next_field_energy]; 
        active_q_mean = [active_q_mean, next_q_mean];
    end

    %% Continue or stop the search
    % Compare with the energy at the start of the round. A sufficient decrease
    % resets the perturbation scale; otherwise shrink it for finer local exploration.
    if best_field_energy < energy_at_round_start * ...
            (1 - minimum_energy_drop_fraction)
        no_improvement_rounds = 0;
        mutation_size = initial_mutation_size;
    else
        no_improvement_rounds = no_improvement_rounds + 1;
        mutation_size = max(minimum_mutation_size, ...
            mutation_size * mutation_decay);
    end

    fprintf('Simulations this round: %d; new eligible successful starting waveforms: %d.\n', ...
        numel(candidate_order), size(next_theta, 2));
    fprintf('Current minimum verified pulse energy: %.6f.\n', best_field_energy);

    if no_improvement_rounds >= stop_after_no_improvement
        fprintf('No reduction of the verified minimum for %d consecutive rounds; stopping.\n', ...
            no_improvement_rounds);
        break;
    end
end

%% Save and report the final search state
% Persist completed real outcomes, including failures, for later explicit merging.
save_dataset_file(dataset_output_file, ...
    new_theta, new_A, new_E_envelope, ...
    new_Q_mean_all, new_Q_mean_window, new_labels, ...
    physical, sim);

save_log_file(log_output_file, ...
    log_theta, log_field_energy, log_envelope_energy, ...
    log_cnn_score, log_Q_mean_all, log_Q_mean_window, ...
    log_success, log_round, log_parent_Q_window, ...
    Q_window_min_to_continue, cnn_min_score, energy_limit_ratio, ...
    best_theta, best_field_energy, ...
    best_Q_mean_all, best_Q_mean_window, ...
    initial_best_energy, total_real_simulations);

% Report the percentage reduction relative to the initial eligible dataset
% minimum and the total cost in new LLG evaluations.
fprintf('\n=============== Optimization complete ===============\n');
fprintf('Initial minimum verified pulse energy: %.6f (GV/m)^2 ps.\n', ...
    initial_best_energy);
fprintf('Final minimum verified pulse energy: %.6f (GV/m)^2 ps.\n', ...
    best_field_energy);
fprintf('Energy reduction: %.4f%%.\n', ...
    100 * (initial_best_energy - best_field_energy) / initial_best_energy);
fprintf('New LLG simulations: %d.\n', total_real_simulations);
fprintf('Best waveform Q_mean_all: %.4f.\n', best_Q_mean_all);
fprintf('Best waveform Q_mean_window: %.4f.\n', best_Q_mean_window);
fprintf('Best theta:\n');
disp(best_theta(:)');

fprintf('New simulation dataset:\n%s\n', dataset_output_file);
fprintf('Optimization log:\n%s\n', log_output_file);

%% Local functions

function E_field = actual_field_energy(theta, pc)
% Compute the paper energy proxy E0^2 times the envelope-squared trapezoidal integral.

    % Use the individual-envelope interpolation path, as used by simulate_one.
    pulse = generate_pulse(theta(:), ...
        'f_c', pc.f_c, ...
        'T', pc.T_pulse, ...
        'Nt', pc.Nt_pulse, ...
        'K', pc.K, ...
        'E0', pc.E0);

    % Calculate U with trapezoidal integration, omitting constant spatial and
    % polarization factors in accordance with the paper's energy definition.
    t = double(pulse.t(:));
    A_t = double(pulse.A_t(:));
    E_field = pc.E0^2 * trapz(t, A_t.^2);
end

function [A, E_envelope] = training_wave_and_energy(theta, pc)
% Reconstruct the MATLAB-PCHIP envelope and energy supplied to the classifier.

    % The classifier receives the envelope obtained with MATLAB PCHIP, along
    % with the corresponding integrated squared envelope in physical units.
    t = linspace(0, pc.T_pulse, pc.Nt_pulse)';
    control_t = linspace(0, pc.T_pulse, pc.K)';

    A = interp1(control_t, [0; theta(:); 0], t, 'pchip');
    A = max(A, 0);

    E_envelope = pc.E0^2 * trapz(t, A.^2);
end

function p = cnn_score(A, E_envelope, M, physical)
% Apply the saved training normalization and return the CNN success score.

    % Apply the same group averaging and waveform normalization stored during
    % training, using the saved number of input values.
    n_used = double(M.Nt_ds) * double(M.ds_factor);

    A = A(1:n_used);
    A = mean(reshape(A, double(M.ds_factor), double(M.Nt_ds)), 1)';
    A = single((A - double(M.A_mean)) / double(M.A_std));

    % Assemble the scalar branch inputs and standardize each one separately.
    scalar_values = [ ...
        physical.timewindow; ...
        physical.beam_waist; ...
        physical.frequency; ...
        physical.E0; ...
        E_envelope];

    scalar_values = single((scalar_values - double(M.scalar_mean(:))) ./ ...
        double(M.scalar_std(:)));

    % Label the waveform dimensions as time, width, channel and batch (SSCB).
    % The scalar input has five features and one sample (CB).
    wave_input = dlarray( ...
        reshape(A, [double(M.Nt_ds), 1, 1, 1]), 'SSCB');
    scalar_input = dlarray(reshape(scalar_values, [5, 1]), 'CB');

    % Match arrays to the network's declared input names.
    inputs = cell(1, numel(M.dlnet.InputNames));
    for k = 1:numel(inputs)
        input_name = M.dlnet.InputNames{k};

        if strcmp(input_name, 'wave_input')
            inputs{k} = wave_input;
        elseif strcmp(input_name, 'scalar_input')
            inputs{k} = scalar_input;
        else
            error('Unrecognized model input name: %s.', input_name);
        end
    end

    % The network returns an unbounded logit. The sigmoid maps it to [0,1].
    logit = predict(M.dlnet, inputs{:});
    logit = double(gather(extractdata(logit)));
    p = 1 / (1 + exp(-logit));
end

% Generate candidate pulse envelopes by randomly perturbing
% the control amplitudes of a successful starting pulse.
% Each column of trials contains the control amplitudes
% of one candidate waveform.
function trials = make_theta_trials(theta_seed, number_of_trials, mutation_size)

    % Create a column of the initial control vector for each trial waveform.
    n_theta = numel(theta_seed);
    trials = repmat(theta_seed(:), 1, number_of_trials);

    % With equal probability, mutate one to three randomly selected amplitudes
    % or perturb all adjustable amplitudes. Both use Gaussian perturbations.
    for k = 1:number_of_trials
        delta = zeros(n_theta, 1);

        if rand < 0.5
            n_change = randi(min(3, n_theta));
            chosen = randperm(n_theta, n_change);
            delta(chosen) = mutation_size * randn(n_change, 1);
        else
            delta = mutation_size * randn(n_theta, 1);
        end

        % Clip each proposed control amplitude to [0,1].
        trials(:, k) = min(1, max(0, theta_seed(:) + delta));
    end
end

function selected = select_seed_indices(theta, energy, best_theta, wanted, energy_limit)
% Choose diverse verified starting waveforms within the prescribed energy limit.

    % Consider only starting waveforms within the current energy ceiling.
    eligible = find(energy <= energy_limit);
    if isempty(eligible)
        selected = [];
        return;
    end

    % Sort by energy, then initialize the selection with the control vector
    % closest to the best verified waveform.
    [~, order] = sort(energy(eligible), 'ascend');
    eligible = eligible(order);
    wanted = min(wanted, numel(eligible));

    distance_to_best = vecnorm(theta(:, eligible) - best_theta(:), 2, 1);
    [~, closest_position] = min(distance_to_best);
    selected = eligible(closest_position);

    % Add seeds greedily to improve diversity. For each remaining waveform,
    % find its minimum Euclidean distance to any already selected seed.
    while numel(selected) < wanted
        remaining = eligible(~ismember(eligible, selected));
        if isempty(remaining)
            break;
        end

        scores = -inf(1, numel(remaining));
        for k = 1:numel(remaining)
            index = remaining(k);
            distances = vecnorm(theta(:, selected) - theta(:, index), 2, 1);
            scores(k) = min(distances);
        end

        % Choose the waveform with the largest of these minimum distances.
        [~, best_position] = max(scores);
        selected(end + 1) = remaining(best_position); 
    end
end

function duplicate = is_duplicate_theta(theta, existing_theta, distance_limit)
% Reject controls lying within the prescribed Euclidean distance of existing candidates.

    if isempty(existing_theta)
        duplicate = false;
        return;
    end

    % Euclidean distance in the 18-dimensional control space measures how close
    % candidate controls are; this is not a physical distance in real space.
    distances = vecnorm(existing_theta - theta(:), 2, 1);
    duplicate = any(distances < distance_limit);
end

function save_dataset_file(file_name, theta, A, E, Q_mean, Q_window, labels, physical, sim)

    % N is the number of completed simulations and each sample is one column.
    N = numel(labels);

    data = struct();
    data.theta_all = theta;
    data.A_all = A;
    data.E_all = E;
    data.labels = labels;
    data.Q_mean_all = Q_mean;
    data.Q_mean_window_all = Q_window;
    % Mark all optimization samples as non-test records.
    data.is_test = false(1, N);

    % Attach one value of each fixed physical parameter to every new sample.
    data.timewindow_all = repmat(physical.timewindow, 1, N);
    data.beam_waist_all = repmat(physical.beam_waist, 1, N);
    data.frequency_all = repmat(physical.frequency, 1, N);
    data.E_0_all = repmat(physical.E0, 1, N);

    data.t_max = sim.t_max;
    data.dt = sim.dt;
    data.save_interval = sim.save_interval;
    data.grid_num = sim.grid_num;
    data.q_window_ps = sim.q_window_ps;
    data.energy_metric = 'E0^2_integral_A2';

    % Complete the MAT-file write before replacing the previous progress file.
    temp_file = [file_name '.tmp.mat'];
    save(temp_file, '-struct', 'data', '-v7.3');

    [ok, message] = movefile(temp_file, file_name, 'f');
    if ~ok
        error('Failed to save simulation data: %s', message);
    end
end

function save_log_file(file_name, theta, field_energy, envelope_energy, ...
    cnn_scores, Q_mean, Q_window, success, round_number, parent_Q_window, ...
    q_window_threshold, cnn_threshold, energy_limit_ratio, ...
    best_theta, best_energy, best_Q_mean, best_Q_window, ...
    initial_energy, total_simulations)
% Save proposal scores, verified outcomes, and the current best waveform.

    % Store the optimization objective and CNN-input energy separately, together
    % with the prediction and both measured charge statistics.
    log = struct();
    log.theta = theta;
    log.E_field2_integral = field_energy;
    log.E_CNN_input = envelope_energy;
    log.CNN_score = cnn_scores;
    log.Q_mean_all = Q_mean;
    log.Q_mean_window = Q_window;
    log.success = success;
    log.round = round_number;
    log.parent_Q_mean_window = parent_Q_window;

    % Record thresholds and the current verified best result for later inspection.
    log.Q_window_min_to_continue = q_window_threshold;
    log.CNN_min_score = cnn_threshold;
    log.energy_limit_ratio = energy_limit_ratio;

    log.best_theta = best_theta;
    log.best_field_energy = best_energy;
    log.best_Q_mean_all = best_Q_mean;
    log.best_Q_mean_window = best_Q_window;
    log.initial_best_field_energy = initial_energy;
    log.total_real_simulations = total_simulations;

    % Use a temporary file so the previous log is not overwritten until the
    % new version has been successfully written.
    temp_file = [file_name '.tmp.mat'];
    save(temp_file, 'log', '-v7.3');

    [ok, message] = movefile(temp_file, file_name, 'f');
    if ~ok
        error('Failed to save optimization log: %s', message);
    end
end
