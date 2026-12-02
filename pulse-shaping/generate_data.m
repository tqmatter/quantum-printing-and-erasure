%% generate_data.m
% Append real LLG samples to dataset_real.mat.
% Half of the new samples are uniform random samples. The remaining samples
% are rescaled toward an energy interval around the lowest successful energy
% found in the random stage, or in matching existing data when needed.
% All simulated successes and failures are retained. A shuffled random seed
% allows independent sampling runs to generate different waveforms.
% This script updates the working dataset; use a separate copy when the
% frozen training dataset must remain unchanged.

%% generate_data.m

clear; clc;
clear update_progress;
% Locate the directory containing this script and add it to the
% MATLAB search path so that the required auxiliary functions
% can be accessed regardless of the current working directory.
script_dir = fileparts(mfilename('fullpath'));
addpath(script_dir);

%% Sampling and simulation settings
% Set the number of new real LLG simulations, not the number of proposal draws.
% The two stages sample broad waveform shapes first, then sample near the
% lowest observed successful energy.
N_add_total = 5000;
if N_add_total < 2 || N_add_total ~= floor(N_add_total)
    error('N_add_total must be an integer greater than or equal to 2.');
end
% Split the new samples between uniform random and energy-focused controls.
N_add_random = floor(N_add_total/2);
N_add_focus = N_add_total-N_add_random;
% batch_size limits the number of simulations in each reported batch.
batch_size = 40;
% Reserve 20% of the newly generated samples as test data.
% These samples are excluded from training and used only
% to evaluate the CNN's predictive performance.
test_fraction_new = 0.20;
% Define the focused interval as 80% to 120% of the reference energy,
% subject to the physical bound on the control amplitudes.
focus_energy_min_factor = 0.80;
focus_energy_max_factor = 1.20;

% The last quarter of the pulse supplies Q_mean_window. The LLG run
% continues until 1.1*T, allowing post-pulse writing to be evaluated.
pc = pulse_config();
q_window_ps = pc.T_pulse/4;
q_window_start_ps = pc.T_pulse-q_window_ps;
q_window_end_ps = pc.T_pulse;
t_max = pc.T_pulse*1.1;
% Numerical settings used for the paper's training dataset: dt (ps),
% stored-frame interval (integration steps), grid points per direction,
% and beam waist (mm).
dt = 0.002;
save_interval = 10;
grid_num = 120;
beam_waist = 1.0;
output_file = fullfile(script_dir,'dataset_real.mat');
energy_metric = 'E0^2_integral_A2';

%% Load existing data or initialize empty records
% Append only to a compatible dataset; otherwise start from an empty one.
% Do not merge records generated under incompatible numerical settings.
if isfile(output_file)
    old = load(output_file);

    % Standardize dataset field shapes and check that labels agree with measured Q.
    old = prepare_dataset_schema(old);
    required = {'theta_all','labels','Q_mean_all','Q_std_all','Q_mean_window_all'};
    for k = 1:numel(required)
        if ~isfield(old,required{k}), error('Existing data are missing variable %s; append stopped.',required{k}); end
    end
    % Compare the stored pulse configuration and LLG settings before appending.
    if isfield(old,'pc') && ~isequaln(old.pc,pc)
        error('Existing pulse_config differs from the current configuration; append stopped.');
    end
    for cell_name = {'t_max','dt','save_interval','grid_num','q_window_ps'}
        key = cell_name{1};
        if isfield(old,key) && ~isequaln(old.(key),eval(key))
            error('Existing %s differs from the current configuration; append stopped.',key);
        end
    end
    % Check the existing control matrix: one pulse per column and n_free rows.
    theta_old = old.theta_all;
    if size(theta_old,1) ~= pc.n_free, error('Existing theta_all has an incompatible parameter dimension.'); end
    if any(~isfinite(theta_old(:)))
        error('Existing theta_all contains NaN or Inf; inspect the dataset first.');
    end
    if any(theta_old(:) > 1)
        error('Existing data contain theta > 1; repair those records before appending.');
    end
    N_old = size(theta_old,2);
    % Recover the per-sample descriptors and charge diagnostics in row-vector form.
    % Keeping their order aligned preserves the correspondence with theta_all.
    timewindow_old = old.timewindow_all;
    beam_waist_old = old.beam_waist_all;
    frequency_old = old.frequency_all;
    E_0_old = old.E_0_all;
    labels_old = reshape(old.labels,1,[]);
    Q_mean_old = reshape(old.Q_mean_all,1,[]);
    Q_std_old = reshape(old.Q_std_all,1,[]);
    Q_window_old = reshape(old.Q_mean_window_all,1,[]);
    if any([numel(labels_old),numel(Q_mean_old),numel(Q_std_old),numel(Q_window_old)] ~= N_old)
        error('Existing sample counts and label/Q counts do not match.');
    end
    % Use previously stored energies when available; otherwise calculate them.
    % A stored test flag is preserved rather than redrawing the existing split.
    if isfield(old,'E_all'), E_old = reshape(old.E_all,1,[]);
    else, E_old = compute_energy_metric(theta_old,pc); end
    if isfield(old,'is_test'), is_test_old = logical(reshape(old.is_test,1,[]));
    else, is_test_old = false(1,N_old); end
    if any([numel(E_old),numel(is_test_old)] ~= N_old)
        error('Existing energy or test-flag counts do not match.');
    end
    fprintf('Existing samples: %d; appending %d to dataset_real.mat.\n',N_old,N_add_total);
else
    % Initialize arrays with zero columns so the same append operation also works
    % when building a new dataset from scratch.
    old = struct();
    theta_old = zeros(pc.n_free,0); labels_old = zeros(1,0);
    Q_mean_old = zeros(1,0); Q_std_old = zeros(1,0); Q_window_old = zeros(1,0);
    E_old = zeros(1,0); is_test_old = false(1,0);
    timewindow_old = zeros(1,0); beam_waist_old = zeros(1,0);
    frequency_old = zeros(1,0); E_0_old = zeros(1,0);
    N_old = 0;
    fprintf('No dataset_real.mat found; generating a new dataset.\n');
end
fprintf('New samples: %d random and %d focused; batch size at most %d.\n',N_add_random,N_add_focus,batch_size);
fprintf('Energy: E0^2*integral(A^2 dt), in (GV/m)^2 ps; focused range: 0.8-1.2 times E_ref.\n');

%% Uniform-random controls and real simulations
% Initialize the random number generator using the current time
% so that repeated runs generate different random pulse envelopes.
% Store its initial state to allow the sampling process to be reproduced.
rng('shuffle');
sampling_rng_state = rng;
% Draw each interior amplitude independently from a uniform distribution on
% [0,1]. The endpoints are later fixed to zero by generate_pulse.
theta_random = rand(pc.n_free,N_add_random);
random_result = empty_result(N_add_random);
% Simulate the random controls in batches and store each result in the same
% column position as its control vector.
for first = 1:batch_size:N_add_random
    idx = first:min(first+batch_size-1,N_add_random);
    batch_timer = tic;
    out = simulate_samples(theta_random(:,idx),pc,t_max,dt,save_interval, ...
        grid_num,q_window_ps,beam_waist,sprintf('Random sampling %d-%d/%d',idx(1),idx(end),N_add_random));
    random_result = put_result(random_result,out,idx);
    fprintf('Batch: %d samples in %.2f s; random samples completed: %d/%d.\n', ...
        numel(idx),toc(batch_timer),idx(end),N_add_random);
end
% Evaluate the paper's energy measure U = E0^2*integral(A(t)^2 dt).
% Use the minimum successful random energy to locate the low-energy region.
E_random = compute_energy_metric(theta_random,pc);
random_success = random_result.labels == 1;
if any(random_success)
    E_focus_reference = min(E_random(random_success));
    E_focus_reference_source = 'Successful samples from the initial random sampling stage';
else

    % If this random batch contains no successes, use only existing successful
    % records with the same duration, waist, frequency, and field scale.
    old_success = labels_old == 1 & timewindow_old == pc.T_pulse & ...
        beam_waist_old == beam_waist & frequency_old == pc.f_c & E_0_old == pc.E0;
    if any(old_success)
        E_focus_reference = min(E_old(old_success));
        E_focus_reference_source = 'Successful samples from the existing dataset (no successes in the initial random sampling stage)';
    else
        error('No successful samples in the random batch or existing data; cannot define the focus energy.');
    end
end
fprintf('Random successes: %d/%d; E_ref=%.8g; source: %s.\n', ...
    sum(random_success),N_add_random,E_focus_reference,E_focus_reference_source);

%% Energy-focused controls with bounded amplitudes

% Preallocate the new controls and their requested target energies.
theta_focus = zeros(pc.n_free,N_add_focus);
E_target = zeros(1,N_add_focus);

% Restrict the upper target energy to that of the pulse with
% all adjustable control amplitudes equal to one.
E_max_theta1 = compute_energy_metric(ones(pc.n_free,1),pc);
E_target_low = E_focus_reference * focus_energy_min_factor;
E_target_high = min(E_focus_reference * focus_energy_max_factor,E_max_theta1);
if E_target_low > E_target_high
    error(['The focused energy range cannot be reached with theta <= 1.' ...
        'Minimum target energy %.6g exceeds the theta=1 energy %.6g.'], ...
        E_target_low,E_max_theta1);
end

% Repeatedly draw extra random controls until enough valid rescaled waveforms
% have been collected, or the proposal limit is reached.
n_focus_filled = 0;
n_focus_proposals = 0;
max_focus_proposals = 100*N_add_focus;
while n_focus_filled < N_add_focus
    n_need = N_add_focus-n_focus_filled;
    n_draw = min(max(batch_size,2*n_need),max_focus_proposals-n_focus_proposals);
    if n_draw <= 0
        error('Insufficient focused samples with theta<=1 after %d proposals.',n_focus_proposals);
    end

    % For each independently drawn control vector, calculate its initial energy.
    theta_raw = rand(pc.n_free,n_draw);
    E_raw = compute_energy_metric(theta_raw,pc);
    if any(E_raw <= 0), error('A random waveform has nonpositive energy and cannot be rescaled.'); end

    % Draw target energies uniformly within the focused interval.
    % For an envelope scaled by a common factor, energy scales as amplitude
    % squared. Use sqrt(E_target/E_raw) to rescale the control vector.
    E_target_candidate = E_target_low + ...
        (E_target_high-E_target_low).*rand(1,n_draw);
    divisor_candidate = sqrt(E_raw./E_target_candidate);
    theta_candidate = theta_raw./divisor_candidate;

    % Reject any rescaled controls outside [0,1] or containing NaN/Inf.
    valid_candidate = all(theta_candidate >= 0 & theta_candidate <= 1,1) & ...
        all(isfinite(theta_candidate),1);
    n_focus_proposals = n_focus_proposals+n_draw;
    valid_idx = find(valid_candidate);
    n_take = min(n_need,numel(valid_idx));

    % Keep only as many valid proposals as are still needed. This preserves the
    % association between each control column and its requested energy.
    if n_take > 0
        valid_idx = valid_idx(1:n_take);
        dst = n_focus_filled+(1:n_take);
        theta_focus(:,dst) = theta_candidate(:,valid_idx);
        E_target(dst) = E_target_candidate(valid_idx);
        n_focus_filled = n_focus_filled+n_take;
    end

    fprintf('Valid focused samples: %d/%d; proposals drawn: %d.\n', ...
        n_focus_filled,N_add_focus,n_focus_proposals);
    if n_focus_proposals >= max_focus_proposals && n_focus_filled < N_add_focus
        error('Could not obtain enough focused samples with theta<=1 after %d proposals.', ...
            n_focus_proposals);
    end
end

% Run LLG for every accepted focused waveform and record both outcomes.
focus_result = empty_result(N_add_focus);
for first = 1:batch_size:N_add_focus
    idx = first:min(first+batch_size-1,N_add_focus);
    batch_timer = tic;
    out = simulate_samples(theta_focus(:,idx),pc,t_max,dt,save_interval, ...
        grid_num,q_window_ps,beam_waist,sprintf('Focused sampling %d-%d/%d', ...
        idx(1),idx(end),N_add_focus));
    focus_result = put_result(focus_result,out,idx);
    fprintf('Batch: %d samples in %.2f s; focused samples completed: %d/%d.\n', ...
        numel(idx),toc(batch_timer),idx(end),N_add_focus);
end
%% Append and save all sample fields
% Concatenate the random and focused simulation outputs. E_target records the
% assigned energies of the rescaled focused waveforms.
theta_add = [theta_random,theta_focus];
labels_add = [random_result.labels,focus_result.labels];
Q_mean_add = [random_result.Q_mean_last,focus_result.Q_mean_last];
Q_std_add = [random_result.Q_std_last,focus_result.Q_std_last];
Q_window_add = [random_result.Q_mean_window,focus_result.Q_mean_window];
E_add = [E_random,E_target];
% Randomly assign 20% of the newly generated samples to the test set.
% Preserve the existing training and test assignments of previously
% generated samples.
is_test_add = false(1,N_add_total);
N_test_add = round(test_fraction_new*N_add_total);
if N_test_add > 0, is_test_add(randperm(N_add_total,N_test_add)) = true; end

% Append the newly generated samples to the existing dataset.
% Keep all quantities in the same sample order so that each
% control vector is associated with its corresponding
% simulation results, energy, and test-set assignment.
theta_all = [theta_old,theta_add];
labels = [labels_old,labels_add];
Q_mean_all = [Q_mean_old,Q_mean_add];
Q_std_all = [Q_std_old,Q_std_add];
Q_mean_window_all = [Q_window_old,Q_window_add];
E_all = [E_old,E_add];
is_test = [is_test_old,is_test_add];

% Store the physical parameters for each new pulse (ps, mm, THz, GV/m).
timewindow_all = [timewindow_old,repmat(pc.T_pulse,1,N_add_total)];
beam_waist_all = [beam_waist_old,repmat(beam_waist,1,N_add_total)];
frequency_all = [frequency_old,repmat(pc.f_c,1,N_add_total)];
E_0_all = [E_0_old,repmat(pc.E0,1,N_add_total)];
N_samples = size(theta_all,2);
N_test = sum(is_test); N_train = N_samples-N_test; N_test_samples = N_test;
test_fraction_actual = N_test/max(N_samples,1);

% Copy the existing structure so its compatible metadata remains available.
data = old;

% When source identifiers are present, append an identifier for the new records.
if isfield(data,'dataset_source_id')
    if numel(data.dataset_source_id) ~= N_old
        error('Existing dataset_source_id count does not match the existing sample count.');
    end
    data.dataset_source_id = [reshape(data.dataset_source_id,1,[]), ...
        zeros(1,N_add_total,'like',data.dataset_source_id)];
end

% Store the common dataset fields and numerical/sampling metadata.
if isfield(data,'theta_divisor_all'), data = rmfield(data,'theta_divisor_all'); end
data.theta_all = theta_all; data.labels = labels;
data.Q_mean_all = Q_mean_all; data.Q_std_all = Q_std_all;
data.Q_mean_window_all = Q_mean_window_all; data.E_all = E_all;
data.energy_metric = energy_metric; data.is_test = is_test;
data.timewindow_all = timewindow_all; data.beam_waist_all = beam_waist_all;
data.frequency_all = frequency_all; data.E_0_all = E_0_all;
data.N_samples = N_samples; data.N_train = N_train;
data.N_test = N_test; data.N_test_samples = N_test_samples;
data.test_fraction_actual = test_fraction_actual;
data.sampling_method = 'half_iid_random_then_half_energy_scaled_theta_le_1';
data.sampling_rng_state = sampling_rng_state;
data.q_window_ps = q_window_ps; data.q_window_start_ps = q_window_start_ps;
data.q_window_end_ps = q_window_end_ps; data.q_window_reference = 'pulse_end';
data.t_max = t_max; data.dt = dt; data.save_interval = save_interval;
data.grid_num = grid_num; data.pc = pc;
data.N_random_first = N_add_random; data.N_focus = N_add_focus;
data.N_add_total = N_add_total;
data.focus_energy_min_factor = focus_energy_min_factor;
data.focus_energy_max_factor = focus_energy_max_factor;
data.E_focus_reference = E_focus_reference;
data.E_focus_reference_source = E_focus_reference_source;
data.target_energy_focus = E_target;

% Apply the shared label and field conventions before writing dataset_real.mat.
% This replaces the working dataset; use a separate copy when reproducing training.
data = prepare_dataset_schema(data);
save(output_file,'-struct','data','-v7.3');

fprintf('Saved: %s; total %d samples (training pool %d, test %d).\n', ...
    output_file,N_samples,N_train,N_test);
fprintf('New successes: %d/%d (%.1f%%); focused target energy %.8g-%.8g.\n', ...
    sum(labels_add==1),N_add_total,100*mean(labels_add),min(E_target),max(E_target));

%% Visualize the dataset

% Plot the numbers of successful and unsuccessful samples
% in the training pool and test set.
%
% Plot the end-of-pulse mean topological charge as a function
% of pulse energy, using different colors to distinguish
% successful and unsuccessful writing.

figure('Position',[50 50 1100 420]);
subplot(1,2,1);
bar([sum(labels(~is_test)==0),sum(labels(~is_test)==1); ...
     sum(labels(is_test)==0),sum(labels(is_test)==1)]);
set(gca,'XTickLabel',{'Training pool','Held-out test set'});
legend({'Failure','Success'},'Location','best'); ylabel('Sample count');
grid on; box on; title('Dataset class distribution');
subplot(1,2,2);
scatter(E_all(~is_test),Q_mean_window_all(~is_test),10,labels(~is_test),'filled');
hold on;
scatter(E_all(is_test),Q_mean_window_all(is_test),18,labels(is_test),'o','LineWidth',1.1);
xlabel('E_0^2∫A(t)^2dt  ((GV/m)^2·ps)');
ylabel(sprintf('Mean Q over the last %.1f ps of the pulse',q_window_ps));
legend({'Training samples','Held-out test samples'},'Location','best');
grid on; box on; title('Energy, end-of-pulse mean Q, and sample source');
sgtitle('Simulation-labeled dataset');

%% Local functions
function r = empty_result(n)
% Allocate result arrays for a batch of real simulations.
    % The label is binary; Q_mean_last and Q_std_last refer to the post-pulse
    % interval, while Q_mean_window refers to the end of the driving pulse.
    r.labels = zeros(1,n);
    r.Q_mean_last = zeros(1,n);
    r.Q_std_last = zeros(1,n);
    r.Q_mean_window = zeros(1,n);
end

function target = put_result(target,source,idx)
% Place each completed batch into its original sample positions.
    % Indexing with idx preserves the original order even when simulations finish
    % in a different order on parallel workers.
    target.labels(idx) = source.labels;
    target.Q_mean_last(idx) = source.Q_mean_last;
    target.Q_std_last(idx) = source.Q_std_last;
    target.Q_mean_window(idx) = source.Q_mean_window;
end
function E = compute_energy_metric(theta, pc)
% Evaluate the established sampled-sum energy used by the dataset and CNN.

    % Process the control matrix in moderate-size batches to limit memory usage.
    % generate_pulse already includes E0^2 in its returned energy measure.
    N = size(theta, 2);
    E = zeros(1, N);
    batch_size = 256;
    for first = 1:batch_size:N
        idx = first:min(first + batch_size - 1, N);
        pulse = generate_pulse(theta(:, idx), ...
            'f_c', pc.f_c, 'T', pc.T_pulse, 'Nt', pc.Nt_pulse, ...
            'K', pc.K, 'E0', pc.E0);
        E(idx) = pulse.energy;
    end
end

function out = simulate_samples(theta, pc, t_max, dt, ...
        save_interval, grid_num, q_window_ps, beam_waist, stage_name)
% Run the real simulator in parallel and classify the post-pulse mean charge.

    % Allocate one writing label and three charge diagnostics per input waveform.
    N = size(theta, 2);
    labels_local = zeros(1, N);
    Q_mean_last_local = zeros(1, N);
    Q_std_last_local = zeros(1, N);
    Q_mean_window_local = zeros(1, N);

    % The DataQueue sends completed-simulation progress from workers to the
    % client, where update_progress reports the aggregate count.
    dq = parallel.pool.DataQueue;
    afterEach(dq, @update_progress);
    send(dq, struct('reset', true, 'N_total', N, 'stage', stage_name));

    % Each iteration runs an independent LLG trajectory and returns output.
    % Use fast mode because full magnetization histories are not needed for training.
    parfor k = 1:N
        result = simulate_one(theta(:, k), ...
            'mode', 'fast', 't_max', t_max, 'dt', dt, ...
            'save_interval', save_interval, 'grid_num', grid_num, ...
            'q_window_ps', q_window_ps, 'beam_waist', beam_waist, 'verbose', false);
        labels_local(k) = result.has_skyrmion;
        Q_mean_last_local(k) = result.Q_mean_last;
        Q_std_last_local(k) = result.Q_std_last;
        Q_mean_window_local(k) = result.Q_mean_window;

        send(dq, struct('reset', false, 'N_total', N, ...
            'stage', stage_name, 'skyrmion', result.has_skyrmion));
    end
    fprintf('\n');

    % Return the compact summaries in exactly the same order as the input columns.
    out.labels = labels_local;
    out.Q_mean_last = Q_mean_last_local;
    out.Q_std_last = Q_std_last_local;
    out.Q_mean_window = Q_mean_window_local;
end

function update_progress(msg)
% Update the displayed batch progress using the completed-simulation count.

    % Keep progress counters between messages within a single batch.
    persistent done positive_count start_time n_total current_stage

    % A reset message initializes the counters before the workers begin.
    if msg.reset
        done = 0;
        positive_count = 0;
        start_time = tic;
        n_total = msg.N_total;
        current_stage = msg.stage;
        return;
    end

    % For each completed simulation, update the success count and estimate the
    % remaining wall-clock time from the average completion rate.
    done = done + 1;
    positive_count = positive_count + msg.skyrmion;
    if mod(done, 10) == 0 || done >= n_total
        elapsed = toc(start_time);
        rate = done / max(elapsed, eps);
        pct = 100 * done / n_total;
        eta = (n_total - done) / max(rate, eps);
        fprintf('\r%s: %5.1f%% | %d/%d | success %d (%.1f%%) | ETA %.0f s', ...
            current_stage, pct, done, n_total, positive_count, ...
            100 * positive_count / done, eta);
    end
end

