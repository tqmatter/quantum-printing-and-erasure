%% surrogate_train.m
% Train a convolutional neural network (CNN) to predict whether an
% optical pulse produces a skyrmion that remains after the pulse.
%
% Input data:
%   dataset_real.mat contains pulse control amplitudes, integrated pulse
%   energies, physical parameters, and success labels obtained from LLG
%   simulations. A label of 1 indicates a successful writing event
%   (0.9 <= post-pulse mean Q <= 1.1); a label of 0 indicates failure.
%
% Network inputs and output:
%   1. The dimensionless pulse envelope A(t), sampled at successive times.
%   2. The pulse energy U, together with four physical parameters:
%      pulse duration, beam waist, optical frequency, and field prefactor.
%      These four parameters are fixed in this study, leaving the envelope
%      and energy as the quantities that vary between training samples.
%   The output is one success score p_CNN in [0,1], obtained by applying
%   a sigmoid function to the final network output. The network predicts
%   a binary writing outcome rather than the value of Q itself.
%   Because the loss is class-weighted, the score is not necessarily a
%   calibrated probability of success. LLG simulations remain the
%   physical verification of newly proposed pulses.
%
% Training procedure:
%   1. Separate the data into training, validation, and test subsets.
%   2. Reconstruct and preprocess the pulse envelopes and scalar inputs.
%   3. Calculate class weights within energy intervals.
%   4. Train the CNN by minimizing a weighted binary cross-entropy loss.
%   5. Select the network with the best validation performance.
%   6. Evaluate the selected network on the reserved test samples.
%
% Output file: surrogate_classifier.mat containing the selected CNN,
% preprocessing parameters, data indices, and classification results.
% The training script uses existing LLG data and does not run new simulations.

%% Training configuration

clear;
clc;
close all;
% Set a fixed seed for MATLAB's random number generator (Mersenne Twister).
% This fixes the random data split, network initialization, and subsequent
% training draws for reproducibility under the same numerical environment.
rng(20261026, 'twister');

total_timer = tic;

%% Training settings

% An epoch is one complete pass through the training subset.
% Train for at most 100 epochs. Stop earlier if the validation score
% has not improved for the specified number of consecutive epochs,
% subject to a minimum of 15 training epochs.
max_epochs = 100;
early_stop_patience = 12;

% Divide the training subset into mini-batches for gradient calculation.
% Each mini-batch contains at most 64 simulated pulses and produces one
% update of the network's weights and biases. Using batches reduces memory
% requirements and provides many updates during each epoch.
batch_size = 64;
% Initial learning rate: controls the overall magnitude of Adam updates.
learn_rate = 1e-3;
% L2 strength: sets the penalty for large network weight magnitudes.
l2_strength = 1e-4;

% Successful and unsuccessful pulses may be unevenly distributed in energy.
% Divide the training data into approximately equal-population energy
% intervals and assign larger loss weights to the rarer class in each one.
% Limit the individual weights before their final normalization.
n_energy_bins_requested = 8;
max_sample_weight = 20;

% Use the CPU for the training run reported in this study.
% The optional GPU path changes the device used for network calculations.
use_gpu = false;

%% Load the dataset

% Locate the script and its supporting functions relative to this file.
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end
addpath(script_dir);

data_file = fullfile(script_dir, 'dataset_real.mat');
if ~isfile(data_file)
    error('Cannot find dataset: %s', data_file);
end

% Load the simulation dataset into the MATLAB structure D.
D = load(data_file);

% Each column of theta_all contains the 18 adjustable envelope amplitudes
% of one pulse; the two zero-valued endpoints are added by generate_pulse.
% labels, E_all, and is_test contain one value for each corresponding pulse.
% labels = 1 for successful skyrmion writing and 0 for failure.
% E_all is the paper's energy measure U = E0^2*integral(A(t)^2 dt),
% evaluated in (GV/m)^2 ps. 
% is_test is a logical flag marking samples reserved for the test subset.
theta_all = double(D.theta_all);
labels = double(D.labels(:));
E_all = double(D.E_all(:));
is_test = logical(D.is_test(:));

% Use the number of control columns as the common sample count and check
% that the arrays describing the same pulses are consistent.
N = size(theta_all, 2);

if numel(labels) ~= N || numel(E_all) ~= N || numel(is_test) ~= N
    error('theta_all, labels, E_all and is_test have inconsistent sizes.');
end

% The classifier is binary; no other label values are valid.
if any(~ismember(labels, [0 1]))
    error('labels must contain only zero and one.');
end

% Nonfinite controls or energies cannot be used for training.
if any(~isfinite(theta_all(:))) || any(~isfinite(E_all))
    error('theta_all or E_all contains NaN or Inf.');
end

% Prefer the pulse configuration stored with the simulation dataset.
if isfield(D, 'pc')
    pc = D.pc;
else
    pc = pulse_config();
end

% Each sample also has four physical descriptors: duration (ps), waist (mm),
% optical frequency (THz), and electric-field amplitude prefactor (GV/m).
% Although these four quantities are fixed in this study, they are kept as
% separate inputs to allow the network structure to be used with datasets
% covering different optical conditions in future studies.
% The stored dataset values take precedence over default values.
timewindow_all = get_sample_field( ...
    D, 'timewindow_all', N, pc.T_pulse);

beam_waist_all = get_sample_field( ...
    D, 'beam_waist_all', N, 1);

frequency_all = get_sample_field( ...
    D, 'frequency_all', N, pc.f_c);

E_0_all = get_sample_field( ...
    D, 'E_0_all', N, pc.E0);

fprintf('Total samples: %d\n', N);
fprintf('Success: %d; failure: %d\n', ...
    sum(labels == 1), sum(labels == 0));
fprintf('Success fraction: %.2f%%\n', 100 * mean(labels));
fprintf('Classification threshold is fixed at 0.5.\n');

%% Split training, validation, and held-out test data

% Reserve the test pulses according to the is_test flags stored in the
% simulation dataset. These pulses must not determine network weights,
% fitted preprocessing parameters, loss weights, or the selected epoch.
% They are evaluated only after training and model selection are complete.
idx_test = find(is_test);
idx_pool = find(~is_test);

if isempty(idx_test) || isempty(idx_pool)
    error('is_test must contain both held-out and training-pool samples.');
end

% Both writing outcomes are necessary for meaningful test metrics.
if numel(unique(labels(idx_test))) < 2
    error('Held-out test data must contain both classes.');
end

% Split the remaining, non-test samples into training and validation subsets.
% Take approximately 20% of each class separately for validation, so both
% writing outcomes are represented. Training data are used to fit the
% network; validation data are used to monitor and select the model.
[idx_train, idx_val] = split_train_validation( ...
    idx_pool, labels, 0.20);

fprintf('\nSplit: train %d, validation %d, test %d.\n', ...
    numel(idx_train), numel(idx_val), numel(idx_test));
fprintf('Train success: %d; failure: %d\n', ...
    sum(labels(idx_train) == 1), sum(labels(idx_train) == 0));
fprintf('Validation success: %d; failure: %d\n', ...
    sum(labels(idx_val) == 1), sum(labels(idx_val) == 0));
fprintf('Test success: %d; failure: %d\n', ...
    sum(labels(idx_test) == 1), sum(labels(idx_test) == 0));

%% Reconstruct and downsample the envelopes

% Each pulse envelope initially contains 2000 uniformly spaced samples.
% Because the envelope is smoothly interpolated, successive time samples
% contain closely related information. Average neighboring groups of four
% values to reduce each waveform to 500 inputs and lower the training cost.
% This operation preserves the chronological ordering of the pulse.
ds_factor = 4;
Nt = double(pc.Nt_pulse);
Nt_ds = floor(Nt / ds_factor);

if Nt_ds < 16
    error('Too few downsampled values; check pc.Nt_pulse and ds_factor.');
end

fprintf('\nRebuilding pulse envelopes...\n');
wave_timer = tic;

% Reconstruct the sampled envelope A(t) directly from the control amplitudes
% of every pulse, using the stored pulse duration.
% build_waveforms performs the averaging in batches and returns one
% downsampled envelope per column, in the original dataset order.
A_all = build_waveforms( ...
    theta_all, timewindow_all, pc, ds_factor, Nt_ds);

fprintf('Waveforms rebuilt in %.1f s.\n', toc(wave_timer));
fprintf('Waveform length: %d original -> %d input values.\n', Nt, Nt_ds);

%% Standardize inputs using training data only

% Standardization gives the network inputs a common numerical scale,
% which helps make weight updates less sensitive to the original magnitudes.
% Calculate a single mean and standard deviation over all 500 envelope
% values of all training pulses. The mean is not calculated separately
% for each pulse, since that would alter the amplitude differences between
% physically distinct pulses.
A_mean = mean(double(A_all(:, idx_train)), 'all');
A_std = std(double(A_all(:, idx_train)), 0, 'all');

if ~isfinite(A_std) || A_std <= eps
    error('Invalid training waveform standard deviation.');
end

% Apply A_norm = (A - A_mean)/A_std to every envelope sample.
% The training values define the same transformation for the validation
% and test subsets, preventing information from those subsets from entering
% the fitted preprocessing. Conversion to single precision matches the
% numerical representation used by the neural network.
A_norm = single((double(A_all) - A_mean) / A_std);

% The separate scalar-input branch gives the CNN direct access to the
% integrated driving strength U. Although U can be calculated from A(t),
% supplying it explicitly lets the network combine total energy with the
% temporal arrangement of the envelope. The four fixed optical descriptors
% are also included in the input vector in the following order.
scalar_names = { ...
    'timewindow_ps', ...
    'beam_waist_mm', ...
    'frequency_THz', ...
    'E_0_GV_per_m', ...
    'E0_squared_integral_A2'};

% Assemble a 5-by-N matrix of physical input values, one column per pulse.
% Unlike the envelope, these scalar quantities have different physical units.
X_scalar_raw = [ ...
    timewindow_all(:)'; ...
    beam_waist_all(:)'; ...
    frequency_all(:)'; ...
    E_0_all(:)'; ...
    E_all(:)'];

% Standardize each physical quantity independently. For scalar j,
% X_norm(j,:) = (X_raw(j,:) - mu_j)/sigma_j,
% where mu_j and sigma_j are determined only from the training sample IDs.
scalar_mean = mean(X_scalar_raw(:, idx_train), 2);
scalar_std = std(X_scalar_raw(:, idx_train), 0, 2);

% A quantity that is constant across the training set has no variation
% from which a physical dependence could be learned. Its standard
% deviation is zero (or numerically very small). Replace its denominator
% by one instead of dividing by zero. Exactly constant inputs then map to
% zero, while their input positions remain present in the network.
constant_scalar = ~isfinite(scalar_std) | scalar_std < 1e-12;
scalar_std(constant_scalar) = 1;

X_scalar = single( ...
    (X_scalar_raw - scalar_mean) ./ scalar_std);

fprintf('\nTraining-only scalar normalization:\n');
for k = 1:numel(scalar_names)
    if constant_scalar(k)
        fprintf('%s: constant in training; standardized to zero.\n', ...
            scalar_names{k});
    else
        fprintf('%s: mean %.6g, standard deviation %.6g\n', ...
            scalar_names{k}, scalar_mean(k), scalar_std(k));
    end
end

%% Compute class weights within training-energy intervals

% The global 40:60 class ratio does not guarantee that both outcomes are
% sufficiently represented at each energy. In the low-energy region, for
% example, successful writing is much rarer than failure.
% To prevent the loss from being dominated by the common outcome within
% each energy interval, assign a larger loss weight to samples from the
% less frequent class. This helps the classifier learn the distinctions
% near the writing-energy threshold.
% The intervals and weights are determined entirely from the training set.
% See make_energy_weights for the precise construction and normalization.
[sample_weights, energy_bin_info] = make_energy_weights( ...
    E_all, labels, idx_train, ...
    n_energy_bins_requested, max_sample_weight);

fprintf('\nTraining energy bins and class weights:\n');
fprintf('Bin | Samples | Success | Failure | Positive weight | Negative weight\n');

% Display sample counts and the corresponding class weights for every
% energy interval. These are the weights before global normalization.
for b = 1:numel(energy_bin_info)
    s = energy_bin_info(b);
    fprintf('%3d  | %6d | %6d | %6d | %8.3f | %8.3f\n', ...
        b, s.n_total, s.n_positive, s.n_negative, ...
        s.w_positive, s.w_negative);
end

fprintf('Training sample weights: %.3f to %.3f\n', ...
    min(sample_weights(idx_train)), ...
    max(sample_weights(idx_train)));

%% Construct the two-input, single-output CNN

% The network consists of a waveform branch, a scalar branch, and a final
% classification stage. The waveform branch learns temporal features;
% the scalar branch makes the integrated energy explicitly available.
% These two descriptions are combined before determining writing success.
%
% MATLAB represents the time sequence as an input of size 500 x 1 x 1.
% The first dimension is time, the second has width one, and the third
% is the single input channel. Using 2D convolutions with filters of width
% one therefore implements convolution along the temporal direction.
% The samples have already been standardized; the layer applies no further
% input normalization.
wave_layers = [
    imageInputLayer([Nt_ds 1 1], ...
        'Normalization', 'none', ...
        'Name', 'wave_input')

    % First convolutional stage: 500 x 1 -> 500 x 8 -> 250 x 8.
    % Eight filters, each spanning seven neighboring time samples, form
    % weighted sums of the local envelope plus adjustable offsets.
    % Shared coefficients are applied along the entire pulse. A filter
    % can respond, for example, to a local increase or decrease in amplitude.
    % The 'same' padding adds zeros at the sequence boundaries to maintain
    % 500 time positions for each filter.
    % The rectified linear unit (ReLU), max(0,x), introduces nonlinearity, and
    % max pooling keeps the largest response in each pair of neighboring
    % time positions. This reduces the temporal length from 500 to 250
    % while retaining strong local features for subsequent processing.
    convolution2dLayer([7 1], 8, ...
        'Padding', 'same', ...
        'Name', 'wave_conv1')
    reluLayer('Name', 'wave_relu1')
    maxPooling2dLayer([2 1], ...
        'Stride', [2 1], ...
        'Name', 'wave_pool1')

    % Second convolutional stage: 250 x 8 -> 250 x 16 -> 125 x 16.
    % Each of the sixteen filters combines five adjacent time positions
    % from all eight response channels of the preceding stage. The result
    % can respond to more complex combinations of local waveform features.
    % ReLU is followed by a second max-pooling operation of width two,
    % which reduces the temporal length from 250 to 125.
    convolution2dLayer([5 1], 16, ...
        'Padding', 'same', ...
        'Name', 'wave_conv2')
    reluLayer('Name', 'wave_relu2')
    maxPooling2dLayer([2 1], ...
        'Stride', [2 1], ...
        'Name', 'wave_pool2')

    % Third convolutional stage: 125 x 16 -> 125 x 32.
    % Thirty-two filters combine responses from three adjacent time positions
    % across the sixteen channels. This builds more complex temporal features.
    % ReLU is applied again, with no additional pooling, preserving the
    % remaining 125 time positions for each of the 32 response channels.
    convolution2dLayer([3 1], 32, ...
        'Padding', 'same', ...
        'Name', 'wave_conv3')
    reluLayer('Name', 'wave_relu3')

    % Flatten the 32 response sequences of length 125 into 4000 values.
    % Flattening preserves their entries and their fixed ordering.
    % Each of the 32 fully connected units then forms a weighted sum of
    % all 4000 values, adds a bias, and applies ReLU. Distinct coefficients
    % are assigned to different positions, so features at separated times
    % can be combined and their temporal arrangement can influence the
    % classification. The output is a vector of 32 learned waveform features.
    flattenLayer('Name', 'wave_flatten')
    fullyConnectedLayer(32, 'Name', 'wave_fc')
    reluLayer('Name', 'wave_features')];

% The energy/physical-input branch maps the five standardized scalar inputs
% to sixteen values using a fully connected layer followed by ReLU.
% For the fixed optical conditions used here, only U varies, so these
% sixteen outputs act as learned piecewise-linear functions of energy.
% Their weighted combinations in subsequent layers allow a nonlinear
% energy dependence without introducing additional physical variables.
scalar_layers = [
    featureInputLayer(5, ...
        'Normalization', 'none', ...
        'Name', 'scalar_input')
    fullyConnectedLayer(16, 'Name', 'scalar_fc')
    reluLayer('Name', 'scalar_features')];

% Join the 32 learned waveform features and 16 scalar responses into a
% single vector of 48 entries. The next fully connected layer maps this
% vector to 32 hidden responses, enabling the network to associate a
% particular temporal pattern with its total energy.
% ReLU makes this combination nonlinear. During training, dropout randomly
% sets hidden responses to zero with probability 0.25, discouraging excessive
% dependence on any individual response and helping reduce overfitting.
% The final fully connected layer returns a single real number z (logit).
% The desired score is p_CNN = 1/(1 + exp(-z)). The sigmoid is handled by
% the loss and prediction routines rather than as an additional network layer.
combined_layers = [
    concatenationLayer(1, 2, 'Name', 'combine')
    fullyConnectedLayer(32, 'Name', 'combined_fc')
    reluLayer('Name', 'combined_relu')
    dropoutLayer(0.25, 'Name', 'dropout')
    fullyConnectedLayer(1, 'Name', 'success_logit')];

% Build the network graph and connect the two branches to the corresponding
% inputs of the concatenation layer.
graph = layerGraph();
graph = addLayers(graph, wave_layers);
graph = addLayers(graph, scalar_layers);
graph = addLayers(graph, combined_layers);

graph = connectLayers(graph, 'wave_features', 'combine/in1');
graph = connectLayers(graph, 'scalar_features', 'combine/in2');

% Initialize the network's learnable weights and biases.
% dlnetwork provides the forward evaluation and automatic differentiation
% needed by the custom training loop below.
dlnet = dlnetwork(graph);

if use_gpu
    dlnet = dlupdate(@gpuArray, dlnet);
end

fprintf('\nCNN constructed.\n');

%% Train with weighted classification loss

% Track the best-performing network separately from the network being
% updated. Training may continue after the best epoch has been reached,
% so the selected model must be stored before later updates change it.
% Initialize the best validation score to -Inf so the first finite score
% can become the reference for subsequent improvements.
best_dlnet = dlnet;
best_validation_score = -inf;
best_epoch = 0;
best_validation_metrics = struct();

% stale_epochs counts epochs since the last improvement in the validation
% score. iteration counts every mini-batch update across all epochs.
% Adam maintains running averages of the gradient and squared gradient
% of each network coefficient. These are initially empty and are updated
% at every training iteration together with the network parameters.
stale_epochs = 0;
iteration = 0;
average_gradient = [];
average_squared_gradient = [];
current_learn_rate = learn_rate;

% Reserve arrays to record the training loss and validation metrics after
% each epoch, including epochs that do not improve the selected model.
train_loss_history = nan(max_epochs, 1);
val_accuracy_history = nan(max_epochs, 1);
val_recall_history = nan(max_epochs, 1);
val_specificity_history = nan(max_epochs, 1);
val_precision_history = nan(max_epochs, 1);

fprintf('\nTraining; shuffle samples at every epoch.\n');

% Perform one complete pass through the training data per epoch.
% Each mini-batch contributes one Adam update to the current network.
% The validation subset is used only to assess the network after the epoch,
% without applying gradient updates to the validation samples.
for epoch = 1:max_epochs
    epoch_timer = tic;

    % Randomize the order of the training indices once per epoch.
    % This prevents a fixed sequence of samples or labels from determining
    % the batch composition, while the training membership remains unchanged.
    shuffled_train = idx_train(randperm(numel(idx_train)));
    n_batches = ceil(numel(shuffled_train) / batch_size);
    batch_losses = zeros(n_batches, 1);

    % Select the indices of the current mini-batch. min(...) ensures that
    % the final batch includes all remaining samples without exceeding
    % the total number of training records.
    for batch_number = 1:n_batches
        % Convert the mini-batch number to its first and last sample positions.
        first = (batch_number - 1) * batch_size + 1;
        last = min(batch_number * batch_size, numel(shuffled_train));
        ids = shuffled_train(first:last);

        % Arrange the waveform input as 500 x 1 x 1 x B, where B is the
        % number of pulses in this mini-batch. SSCB denotes two spatial
        % dimensions, one channel dimension, and the batch dimension.
        % The first spatial dimension represents time rather than position
        % in the magnetic film. dlarray supplies dimension labels for MATLAB's
        % deep learning functions and supports automatic differentiation.
        X_wave = reshape(A_norm(:, ids), ...
            [Nt_ds 1 1 numel(ids)]);
        X_wave = dlarray(X_wave, 'SSCB');

        % Arrange the scalar input as 5 x B (five features for each pulse).
        % CB denotes feature/channel and batch dimensions.
        % Y is the true binary writing label for each pulse; W is its
        % energy-dependent weight in the loss. Both are 1 x B arrays.
        % Using the same ids aligns both network inputs, labels, and weights.
        X_phys = dlarray(X_scalar(:, ids), 'CB');

        Y = dlarray(single(labels(ids)'), 'CB');
        W = dlarray(single(sample_weights(ids)'), 'CB');

        % When requested, place the numerical arrays on the same GPU as the network.
        if use_gpu
            X_wave = gpuArray(X_wave);
            X_phys = gpuArray(X_phys);
            Y = gpuArray(Y);
            W = gpuArray(W);
        end

        % Arrange the two arrays in the network's declared input order.
        inputs = arrange_network_inputs(dlnet, X_wave, X_phys);

        % Increment the optimizer iteration once per parameter update.
        iteration = iteration + 1;

        % Evaluate the current network on the mini-batch and calculate its
        % weighted binary cross-entropy loss plus the L2 penalty.
        % dlfeval evaluates classifier_loss while tracing its operations,
        % so dlgradient can compute the derivatives of the loss with respect
        % to all learnable weights and biases (backpropagation).
        % The resulting gradient specifies how a small change of each
        % network coefficient changes the loss.
        [loss, gradients] = dlfeval( ...
            @classifier_loss, dlnet, inputs, Y, W, l2_strength);

        % Adam uses running averages of the gradient and its square to
        % adapt the size of the update for each individual coefficient.
        % The gradient indicates a direction that reduces the loss when
        % followed with a negative step, while the squared-gradient average
        % helps rescale the step when gradients have different magnitudes.
        % The current learning rate controls the overall magnitude of the
        % updates. Both running averages and the network are returned for
        % use in the next mini-batch.
        [dlnet, average_gradient, average_squared_gradient] = adamupdate( ...
            dlnet, gradients, ...
            average_gradient, average_squared_gradient, ...
            iteration, current_learn_rate);

        % Record the scalar loss and remove the automatic-differentiation wrapper.
        batch_losses(batch_number) = ...
            double(gather(extractdata(loss)));
    end

    % Report the arithmetic mean of the mini-batch losses for this epoch.
    train_loss_history(epoch) = mean(batch_losses);

    % Evaluate all validation pulses with the current network.
    % predict disables dropout, giving the deterministic network response
    % for each input rather than applying random training-time masking.
    % Since p_CNN = 1/(1+exp(-z)), p_CNN >= 0.5 is equivalent to z >= 0.
    % Convert the logits to binary classifications using this fixed threshold.
    val_logits = predict_logits( ...
        dlnet, A_norm, X_scalar, idx_val, Nt_ds, use_gpu);

    val_predicted = val_logits >= 0;
    M = classification_metrics(labels(idx_val), val_predicted);

    % Save the unweighted validation measures for plotting after training.
    val_accuracy_history(epoch) = M.accuracy;
    val_recall_history(epoch) = M.recall;
    val_specificity_history(epoch) = M.specificity;
    val_precision_history(epoch) = M.precision;

    % Define the model-selection score as the weakest of three validation
    % measures: success recall, failure recall (specificity), and success
    % precision. This prevents a high overall accuracy from hiding poor
    % performance on one class. A higher selection score means the network
    % performs better on its weakest measure; all three are in [0,1].
    score = min([M.recall, M.specificity, M.precision]);

    % Replace the stored best network only when the validation selection
    % score improves by more than 1e-8. Record that epoch and reset the
    % number of consecutive epochs without improvement.
    % The test subset does not participate in this decision.
    if score > best_validation_score + 1e-8
        best_validation_score = score;
        best_epoch = epoch;
        best_dlnet = dlnet;
        best_validation_metrics = M;
        stale_epochs = 0;
    else
        stale_epochs = stale_epochs + 1;
    end

    % Report the current loss and validation scores before deciding whether
    % to adjust the learning rate or stop.
    fprintf(['Epoch %3d/%d | weighted loss %.4f | ' ...
        'validation accuracy %.1f%% | success recognition %.1f%% | ' ...
        'failure recognition %.1f%% | success precision %.1f%% | %.1f s\n'], ...
        epoch, max_epochs, train_loss_history(epoch), ...
        100 * M.accuracy, ...
        100 * M.recall, ...
        100 * M.specificity, ...
        100 * M.precision, ...
        toc(epoch_timer));

    % If the validation score stops improving, halve the learning rate
    % after every six consecutive non-improving epochs, down to 1e-5.
    % A smaller learning rate allows finer changes to the network
    % coefficients when progress with larger updates has slowed.
    if stale_epochs > 0 && mod(stale_epochs, 6) == 0
        current_learn_rate = max(current_learn_rate / 2, 1e-5);
    end

    % Early stopping avoids continued training when performance on the
    % validation subset no longer improves. Require at least 15 epochs,
    % then stop after early_stop_patience consecutive non-improving epochs.
    % The best selected network is retained even when the final epoch is worse.
    if epoch >= 15 && stale_epochs >= early_stop_patience
        fprintf('No validation improvement for %d epochs; stopping.\n', ...
            early_stop_patience);
        break;
    end
end

% Record the number of completed epochs for the saved training history.
num_epochs_run = epoch;
% Restore the network selected by validation rather than the network from
% the last training iteration. Subsequent metrics all refer to this model.
dlnet = best_dlnet;

fprintf('\nBest epoch: %d\n', best_epoch);
fprintf('Minimum validation classification measure: %.2f%%\n', ...
    100 * best_validation_score);

%% Evaluate the selected model

% Recalculate the predictions using the selected network separately for
% training, validation, and test pulses. Training performance describes
% the fitted data; validation performance was used in model selection.
% The test performance evaluates the model on samples excluded from both
% the fitting process and model selection.
train_logits = predict_logits( ...
    dlnet, A_norm, X_scalar, idx_train, Nt_ds, use_gpu);
train_metrics = classification_metrics( ...
    labels(idx_train), train_logits >= 0);

% Validation predictions (not used for gradient updates).
val_logits = predict_logits( ...
    dlnet, A_norm, X_scalar, idx_val, Nt_ds, use_gpu);
val_metrics = classification_metrics( ...
    labels(idx_val), val_logits >= 0);

% Evaluate the previously reserved test subset only after selecting the model.
test_logits = predict_logits( ...
    dlnet, A_norm, X_scalar, idx_test, Nt_ds, use_gpu);
test_metrics = classification_metrics( ...
    labels(idx_test), test_logits >= 0);

fprintf('\nTraining metrics:\n');
print_metrics(train_metrics);

fprintf('\nValidation metrics:\n');
print_metrics(val_metrics);

fprintf('\n========== Held-out test: %d samples ==========\n', numel(idx_test));
print_metrics(test_metrics);
fprintf('Classification threshold is fixed at 0.5.\n');

%% Report held-out performance by energy interval

% To assess the reliability across the energy range, divide the span of
% the training energies into 20 equal-width intervals. The first and last
% intervals extend to negative and positive infinity so every finite test
% energy is included. These evaluation intervals are separate from the
% roughly equal-population intervals used to calculate training weights.
% No model coefficients are changed by this analysis.
n_test_energy_bins = 20;
train_energy = E_all(idx_train);

test_energy_edges = linspace( ...
    min(train_energy), max(train_energy), n_test_energy_bins + 1);
test_energy_edges(1) = -inf;
test_energy_edges(end) = inf;

fprintf('\nTest metrics by energy interval:\n');

% For each interval, compute the confusion counts and success recall using
% only the test pulses whose energies lie in that interval.
for b = 1:n_test_energy_bins
    in_bin = E_all(idx_test) >= test_energy_edges(b) & ...
        E_all(idx_test) < test_energy_edges(b + 1);

    n_bin = sum(in_bin);

    if n_bin == 0
        fprintf('Bin %2d: no test samples.\n', b);
        continue;
    end

    % Restrict the true labels and predictions to the same test interval.
    y_bin = labels(idx_test(in_bin));
    pred_bin = test_logits(in_bin) >= 0;
    M_bin = classification_metrics(y_bin, pred_bin);

    fprintf(['Bin %2d: N=%d; success=%d; failure=%d; ' ...
        'missed=%d; false-positive=%d; success recognition %.1f%%\n'], ...
        b, n_bin, ...
        sum(y_bin == 1), sum(y_bin == 0), ...
        M_bin.false_negative, M_bin.false_positive, ...
        100 * M_bin.recall);
end

%% Save the model and training records

% Save the network together with all quantities needed to reproduce its
% predictions. A trained network alone is insufficient: future pulses must
% be reconstructed and standardized using the same preprocessing parameters.
model = struct();

% Internal format identifiers allow scripts to check model compatibility.
model.model_version = 3;
model.model_input_version = 3;
model.dlnet = dlnet;

% Record the input representation: one waveform mean, one waveform
% standard deviation, the averaging factor, and the number of input values.
% The scalar input order, fitted means, and fitted scales are likewise
% stored for use in model evaluation and waveform optimization.
model.A_mean = A_mean;
model.A_std = A_std;
model.Nt_ds = Nt_ds;
model.ds_factor = ds_factor;

model.scalar_names = scalar_names;
model.scalar_mean = scalar_mean;
model.scalar_std = scalar_std;
model.constant_scalar = constant_scalar;

% Store the energy intervals and class weighting rule used during training.
model.energy_weighting = ...
    'Training-only energy quantile bins; class-balanced inside each bin';
model.energy_bin_info = energy_bin_info;
model.max_sample_weight = max_sample_weight;

% Store the classification threshold and the validation-selected epoch.
model.decision_threshold = 0.5;
model.best_epoch = best_epoch;
% Save the exact sample indices so the original data splits remain recoverable.
model.train_indices = idx_train;
model.validation_indices = idx_val;
model.test_indices = idx_test;

% Save the classification performance on all three subsets and the
% per-epoch training and validation histories for further analysis.
model.training_metrics = train_metrics;
model.validation_metrics = val_metrics;
model.test_metrics = test_metrics;

model.train_loss_history = train_loss_history(1:num_epochs_run);
model.validation_accuracy_history = ...
    val_accuracy_history(1:num_epochs_run);
model.validation_recall_history = ...
    val_recall_history(1:num_epochs_run);
model.validation_specificity_history = ...
    val_specificity_history(1:num_epochs_run);
model.validation_precision_history = ...
    val_precision_history(1:num_epochs_run);

% Keep the physical and pulse-discretization configuration with the model.
model.pc = pc;
% Record the energy definition for consistency checks in prediction and
% optimization scripts: U = E0^2*integral(A(t)^2 dt).
model.energy_metric = 'E0^2_integral_A2';

% Write the newly trained model in the root folder. The supplied reference
% model remains separate under reference/.
% Save in MAT-file v7.3 format with the structure's fields as variables.
model_file = fullfile(script_dir, 'surrogate_classifier.mat');
save(model_file, '-struct', 'model', '-v7.3');

fprintf('\nModel saved: %s\n', model_file);
fprintf('Elapsed: %.1f minutes.\n', toc(total_timer) / 60);

%% Display training and test figures

% Visualize the optimization loss, validation recognition rates, and
% held-out classifier performance for inspection.
figure('Color', 'w', 'Position', [80 80 1400 420]);

% Panel 1: training objective averaged over mini-batches in each epoch.
subplot(1, 3, 1);
plot(1:num_epochs_run, train_loss_history(1:num_epochs_run), ...
    'b-', 'LineWidth', 1.4);
xlabel('Epoch');
ylabel('Weighted training loss');
title('Training loss');
grid on;
box on;

% Panel 2: the three validation measures used to select the best model.
subplot(1, 3, 2);
plot(1:num_epochs_run, 100 * val_recall_history(1:num_epochs_run), ...
    'b-', 'LineWidth', 1.2);
hold on;
plot(1:num_epochs_run, ...
    100 * val_specificity_history(1:num_epochs_run), ...
    'r-', 'LineWidth', 1.2);
plot(1:num_epochs_run, ...
    100 * val_precision_history(1:num_epochs_run), ...
    'k-', 'LineWidth', 1.2);
xlabel('Epoch');
ylabel('Percent');
ylim([0 100]);
legend({'Success recognition', 'Failure recognition', 'Success precision'}, ...
    'Location', 'best');
title('Validation metrics, fixed threshold 0.5');
grid on;
box on;

% Panel 3: test-set confusion matrix with label order [failure, success].
% Rows are LLG labels, columns are CNN predictions; the diagonal entries
% count correct predictions, and the off-diagonal entries count mistakes.
subplot(1, 3, 3);
confusion = [ ...
    test_metrics.true_negative, test_metrics.false_positive; ...
    test_metrics.false_negative, test_metrics.true_positive];

imagesc(confusion);
colorbar;
xticks([1 2]);
xticklabels({'Predicted failure', 'Predicted success'});
yticks([1 2]);
yticklabels({'True failure', 'True success'});
title('Held-out test: classification counts');

for row = 1:2
    for col = 1:2
        text(col, row, sprintf('%d', confusion(row, col)), ...
            'HorizontalAlignment', 'center', ...
            'FontSize', 14, ...
            'Color', 'w');
    end
end

sgtitle('CNN classifier training');

%% Local functions

function values = get_sample_field(D, field_name, N, default_value)
% Read the physical parameter associated with each pulse in the dataset.
% A dataset may store one common scalar value instead of repeating the
% same number for every sample. Expand a scalar to N entries in that case.
% If the field is missing, use the provided default value.
    if isfield(D, field_name)
        values = double(D.(field_name)(:));
    else
        values = double(default_value);
    end

    % Repeat a single common physical value once for each waveform.
    if isscalar(values)
        values = repmat(values, N, 1);
    end

    if numel(values) ~= N
        error('%s has a different sample count from theta_all.', field_name);
    end

    if any(~isfinite(values))
        error('%s contains NaN or Inf.', field_name);
    end
end

function [idx_train, idx_val] = split_train_validation( ...
        idx_pool, labels, validation_fraction)

    % Initialize the two index vectors; the original dataset itself is unchanged.
    idx_train = [];
    idx_val = [];

    % A stratified split preserves the representation of both classes.
    % Select the failures (class 0) and successes (class 1) separately,
    % then allocate the same validation fraction within each class.
    for class_value = 0:1
        ids = idx_pool(labels(idx_pool) == class_value);

        if numel(ids) < 5
            error('Too few non-test samples for class %d.', class_value);
        end

        % Randomly reorder the indices of the current class and reserve
        % approximately validation_fraction of them. Require at least one
        % validation sample and at least one remaining training sample.
        ids = ids(randperm(numel(ids)));
        n_val = max(1, round(validation_fraction * numel(ids)));

        if n_val >= numel(ids)
            n_val = numel(ids) - 1;
        end

        % Assign the selected indices to validation and the remainder to training.
        idx_val = [idx_val; ids(1:n_val)]; 
        idx_train = [idx_train; ids(n_val+1:end)]; 
    end

    % Randomize the combined training and validation index vectors so
    % their ordering is not determined by the two consecutive class loops.
    idx_train = idx_train(randperm(numel(idx_train)));
    idx_val = idx_val(randperm(numel(idx_val)));
end

function A_ds = build_waveforms(theta, timewindow, pc, ds_factor, Nt_ds)
% Convert pulse controls into the fixed-length waveform input used by the CNN.
% theta contains one column for each pulse; timewindow is its duration (ps).
% pc supplies the pulse sampling and control-point counts.
% ds_factor is the number of adjacent samples averaged into one value.
% A_ds returns Nt_ds averaged amplitudes per pulse in the input order.

    N = size(theta, 2);
    % A_ds contains the reduced waveform samples, one pulse per column.
    % Store the result as single precision, consistent with the network input.
    A_ds = zeros(Nt_ds, N, 'single');

    % Different pulse durations define different time grids. Group pulses
    % of equal duration so they can be reconstructed together.
    % Each reconstruction batch is limited to 256 pulses to control memory
    % usage, while the group and sample order are preserved.
    [time_values, ~, group_id] = unique(timewindow);

    % Maximum number of waveforms reconstructed together.
    generation_batch_size = 256;

    for g = 1:numel(time_values)
        ids_group = find(group_id == g);
        this_time = time_values(g);

        for first = 1:generation_batch_size:numel(ids_group)
            ids = ids_group(first:min( ...
                first + generation_batch_size - 1, numel(ids_group)));

            % Recover the full dimensionless envelope from the control
            % amplitudes. The pulse's actual amplitude is preserved.
            % generate_pulse uses MATLAB PCHIP for a batch of controls
            % and the individual interpolation routine for a single vector.
            pulse = generate_pulse( ...
                theta(:, ids), ...
                'f_c', pc.f_c, ...
                'T', this_time, ...
                'Nt', pc.Nt_pulse, ...
                'K', pc.K);

            % Read the envelope rather than the oscillating electric-field trace.
            A = double(pulse.A_t);

            if size(A, 1) < Nt_ds * ds_factor
                error('generate_pulse returned too few waveform samples.');
            end

            % Downsample by averaging nonoverlapping groups, not by picking
            % every fourth value. First keep a whole number of groups.
            % MATLAB stores arrays column by column, so reshape places each
            % set of ds_factor consecutive time samples in dimension one.
            % mean(A,1) averages each group independently; the final reshape
            % produces Nt_ds values per pulse. For 2000 input samples and
            % ds_factor = 4, this gives 500 amplitude values.
            A = A(1:Nt_ds * ds_factor, :);
            A = reshape(A, ds_factor, Nt_ds, numel(ids));
            A = mean(A, 1);
            A = reshape(A, Nt_ds, numel(ids));

            % Return the averaged values to their original sample positions.
            A_ds(:, ids) = single(A);
        end
    end
end

function [sample_weights, bin_info] = make_energy_weights( ...
        E_all, labels, idx_train, n_bins_requested, max_weight)
% Calculate class-dependent loss weights for the training subset.
% Because the success fraction depends strongly on pulse energy, one pair
% of global class weights may not sufficiently balance the low-energy data.
% Divide the training energies into intervals with roughly equal populations
% and calculate class weights separately in each interval.
% E_all and labels describe the entire dataset; idx_train identifies the
% only samples allowed to determine the bin edges and class weights.

    E_all = double(E_all(:));
    labels = double(labels(:));
    idx_train = idx_train(:);

    % Restrict the fitted energy distribution to the training population.
    E_train = E_all(idx_train);
    n_train = numel(idx_train);

    % Sort the training energies in increasing order. To obtain intervals
    % with approximately the same number of samples, place boundaries near
    % equally spaced positions in the sorted list. The energy width of the
    % intervals can therefore vary according to the sample density.
    [E_sorted, ~] = sort(E_train);

    inner_edges = [];

    % Calculate a boundary near each requested quantile of the sorted
    % energies. Use the midpoint of the two energies on either side of
    % the candidate split; if those energies coincide, omit that boundary
    % instead of splitting samples having exactly the same energy.
    for b = 1:n_bins_requested-1
        cut = round(b * n_train / n_bins_requested);
        cut = max(1, min(n_train - 1, cut));

        left_value = E_sorted(cut);
        right_value = E_sorted(cut + 1);

        if left_value < right_value
            inner_edges(end + 1, 1) = ...
                left_value + (right_value - left_value) / 2; %#ok<AGROW>
        end
    end

    % Keep the distinct interior bin boundaries and extend the first and
    % last intervals to -Inf and Inf. This covers every finite training
    % energy. Repeated energy values can reduce the actual number of bins.
    inner_edges = unique(inner_edges, 'sorted');
    edges = [-inf; inner_edges; inf];

    % Map each training energy to its corresponding interval.
    train_bin = discretize(E_train, edges);
    n_bins = numel(edges) - 1;

    % Initialize all sample weights to one. Only the training indices are
    % assigned fitted class weights; validation and test entries retain one.
    sample_weights = ones(size(E_all));

    % Store bin boundaries, class populations, and assigned class weights.
    bin_info = repmat(struct( ...
        'energy_low', NaN, ...
        'energy_high', NaN, ...
        'n_total', 0, ...
        'n_positive', 0, ...
        'n_negative', 0, ...
        'w_positive', 1, ...
        'w_negative', 1), n_bins, 1);

    % Within each energy interval, count both simulation outcomes.
    for b = 1:n_bins
        local_mask = train_bin == b;
        ids = idx_train(local_mask);
        y = labels(ids);

        % Count real-simulation successes and failures within this energy bin.
        n_pos = sum(y == 1);
        n_neg = sum(y == 0);
        n_total = n_pos + n_neg;

        % If both classes occur in this energy interval, define
        % w_pos = N_bin/(2*N_pos) and w_neg = N_bin/(2*N_neg).
        % Here N_bin is the total sample count, and N_pos and N_neg are
        % the numbers of successful and unsuccessful pulses in this bin.
        % Before capping, the combined weight of each class in the interval
        % is N_bin/2, irrespective of the relative class populations.
        % For example, 10 successes and 90 failures give weights of 5 and
        % approximately 0.556, respectively, so each class has total weight 50.
        if n_pos > 0 && n_neg > 0
            w_pos = n_total / (2 * n_pos);
            w_neg = n_total / (2 * n_neg);

            % Cap each class weight before normalizing all training weights.
            % This limits the influence of a very small number of samples
            % in a sparsely represented class. When one class is absent,
            % no class balance is possible and the existing class keeps unit weight.
            w_pos = min(w_pos, max_weight);
            w_neg = min(w_neg, max_weight);
        else
            w_pos = 1;
            w_neg = 1;
        end

        % Assign the corresponding weight to every training sample in this bin.
        sample_weights(ids(y == 1)) = w_pos;
        sample_weights(ids(y == 0)) = w_neg;

        % Preserve the bin's statistics for training output and inspection.
        bin_info(b).energy_low = edges(b);
        bin_info(b).energy_high = edges(b + 1);
        bin_info(b).n_total = n_total;
        bin_info(b).n_positive = n_pos;
        bin_info(b).n_negative = n_neg;
        bin_info(b).w_positive = w_pos;
        bin_info(b).w_negative = w_neg;
    end

    % Divide all training weights by their common mean, so their final
    % average equals one while their relative values are preserved.
    % The weighted loss later uses the sum of the weights as its denominator.
    % The reported bin weights above are the values before this rescaling.
    mean_weight = mean(sample_weights(idx_train));

    if isfinite(mean_weight) && mean_weight > 0
        sample_weights(idx_train) = ...
            sample_weights(idx_train) / mean_weight;
    end
end

function inputs = arrange_network_inputs(net, X_wave, X_scalar)
% Send the waveform data to the waveform branch and the scalar
% physical parameters to the scalar branch, according to the
% input layer names defined in the network.

    % Construct the ordered list of inputs from their saved names so the
    % waveform and scalar arrays cannot be accidentally swapped.
    inputs = cell(1, numel(net.InputNames));

    % Match by layer name instead of relying on an assumed input ordering.
    for k = 1:numel(net.InputNames)
        switch net.InputNames{k}
            case 'wave_input'
                inputs{k} = X_wave;
            case 'scalar_input'
                inputs{k} = X_scalar;
            otherwise
                error('Unknown network input: %s', net.InputNames{k});
        end
    end
end

function [loss, gradients] = classifier_loss( ...
        net, inputs, Y, W, l2_strength)
% Calculate the weighted binary cross-entropy objective, with an L2 penalty,
% and return its derivatives with respect to the network coefficients.
% Y contains the true labels (1: success; 0: failure). W contains the
% corresponding nonnegative sample weights. The network returns logits z,
% which correspond to sigmoid scores p = 1/(1+exp(-z)).

    % Evaluate the network in training mode, with dropout active.
    % The final layer returns one real-valued logit per sample.
    % stripdims removes the dlarray dimension labels, without detaching
    % the gradient information. Reshape logits, labels, and weights into
    % matching row vectors so the loss can be evaluated element by element.
    z = forward(net, inputs{:});
    z = reshape(stripdims(z), 1, []);

    Y = reshape(stripdims(Y), 1, []);
    W = reshape(stripdims(W), 1, []);

    % For a single pulse, the binary cross-entropy is
    % -[y*log(p) + (1-y)*log(1-p)].
    % A successful pulse (y = 1) is penalized when p is low, and a failed
    % pulse (y = 0) is penalized when p is high.
    % Substitution of the sigmoid gives the stable logit expression below.
    % It avoids evaluating log(0) when p would round to zero or one and
    % avoids exponential overflow for logits of large magnitude.
    per_sample_bce = ...
        max(z, 0) - z .* Y + log(1 + exp(-abs(z)));

    % Multiply each pulse's loss by its class/energy weight and divide by
    % the total weight of the mini-batch. This gives rare outcomes a larger
    % contribution to the gradient without weighting validation or test
    % metrics. The minimum denominator avoids a division by zero.
    weighted_bce = sum(W .* per_sample_bce, 'all') / ...
        max(sum(W, 'all'), 1e-8);

    % L2 regularization discourages extremely large network weights.
    % Sum the squares of all learnable arrays named Weights, excluding
    % biases. This sum is added to the classification objective below.
    l2_sum = 0;
    parameter_names = string(net.Learnables.Parameter);

    % Traverse all trainable parameters and select weight arrays by name.
    for k = 1:numel(parameter_names)
        if parameter_names(k) == "Weights"
            parameter = net.Learnables.Value{k};
            l2_sum = l2_sum + sum(parameter.^2, 'all');
        end
    end

    % The full objective is weighted_bce + (lambda/2)*sum(weights.^2).
    % l2_strength is the coefficient lambda. dlgradient calculates the
    % partial derivatives of this objective with respect to every learnable
    % network parameter. The Adam update in the main loop uses these
    % gradients to adjust the network coefficients.
    loss = weighted_bce + 0.5 * l2_strength * l2_sum;
    gradients = dlgradient(loss, net.Learnables);
end

function logits = predict_logits( ...
        net, A_norm, X_scalar, ids, Nt_ds, use_gpu)
% Evaluate the already-trained network on a specified set of sample indices.
% The function returns one logit per index in the requested order.
% No gradient calculation or network update takes place.

    % Use batches to evaluate the requested sample indices without changing
    % their order, while limiting the memory required for prediction.
    ids = ids(:);
    logits = zeros(numel(ids), 1);
    batch_size = 512;

    % Process at most 512 requested samples per prediction batch.
    for first = 1:batch_size:numel(ids)
        positions = first:min(first + batch_size - 1, numel(ids));
        sample_ids = ids(positions);

        X_wave = reshape(A_norm(:, sample_ids), ...
            [Nt_ds 1 1 numel(sample_ids)]);
        X_wave = dlarray(X_wave, 'SSCB');

        X_phys = dlarray(X_scalar(:, sample_ids), 'CB');

        if use_gpu
            X_wave = gpuArray(X_wave);
            X_phys = gpuArray(X_phys);
        end

        % predict runs the network without the random dropout used during
        % training. Remove dimension labels, extract the numerical values,
        % transfer GPU values to the CPU if needed, and convert to doubles.
        % Store them in the same order as the requested sample indices.
        inputs = arrange_network_inputs(net, X_wave, X_phys);
        z = predict(net, inputs{:});
        z = double(gather(extractdata(stripdims(z))));
        logits(positions) = z(:);
    end
end

function M = classification_metrics(y, predicted)
% Calculate confusion counts, accuracy, success recall, failure recall, and precision.

    y = double(y(:));
    predicted = logical(predicted(:));

    % Define positive = successful writing, negative = failure.
    % TP: y=1 and predicted=1 (correctly predicted success).
    % TN: y=0 and predicted=0 (correctly predicted failure).
    % FP: y=0 and predicted=1 (a false prediction of success).
    % FN: y=1 and predicted=0 (a missed successful pulse).
    tp = sum(predicted & y == 1);
    tn = sum(~predicted & y == 0);
    fp = sum(predicted & y == 0);
    fn = sum(~predicted & y == 1);

    % Overall accuracy = (TP + TN)/N: fraction of all predictions correct.
    % Success recall = TP/(TP+FN): fraction of actual successes identified.
    % Failure specificity = TN/(TN+FP): fraction of actual failures identified.
    % Success precision = TP/(TP+FP): fraction of predicted successes that
    % are genuinely successful in the LLG simulations.
    % All rates are fractions in [0,1] when their denominator is nonzero.
    M = struct();
    M.N = numel(y);
    M.accuracy = safe_ratio(tp + tn, numel(y));
    M.recall = safe_ratio(tp, tp + fn);
    M.specificity = safe_ratio(tn, tn + fp);
    M.precision = safe_ratio(tp, tp + fp);
    M.true_positive = tp;
    M.true_negative = tn;
    M.false_positive = fp;
    M.false_negative = fn;
end

% A rate is undefined if its corresponding class or prediction count is zero.
function value = safe_ratio(numerator, denominator)
    if denominator == 0
        value = NaN;
    else
        value = numerator / denominator;
    end
end

function print_metrics(M)
% Print classification counts and rates without changing model selection.
    % Convert ratios into percentages for the command-window summary.
    fprintf('Overall accuracy: %.2f%%\n', 100 * M.accuracy);
    fprintf('Success recognition: %.2f%%; found %d, missed %d\n', ...
        100 * M.recall, M.true_positive, M.false_negative);
    fprintf('Failure recognition: %.2f%%; correct %d, false-positive %d\n', ...
        100 * M.specificity, M.true_negative, M.false_positive);
    fprintf('Success precision: %.2f%%\n', 100 * M.precision);
end
