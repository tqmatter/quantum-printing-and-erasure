%% Evaluate the paper's held-out CNN predictions
% Load the trained classifier and regenerate predictions for the reserved test
% pulses. No training or magnetization simulation is performed. The resulting
% cnn_test_results structure is the input to the two CNN plotting scripts.
clear; clc;
root = fileparts(mfilename('fullpath'));
addpath(root);
model_file = fullfile(root,'reference','surrogate_classifier.mat');
dataset_file = fullfile(root,'dataset_real.mat');

% M contains the network and fitted preprocessing; D contains measured LLG
% labels, control amplitudes, and energy for the same samples.
M = load(model_file);
D = load(dataset_file);
% Check that the input representation, sample count, held-out membership,
% and scalar ordering match the supplied classifier.
if M.model_input_version ~= 3
    error('This analysis script requires model input version 3.');
end
N_main = size(D.theta_all,2);
if N_main ~= numel(M.train_indices)+numel(M.validation_indices)+ ...
        numel(M.test_indices)
    error('Model sample indices do not match the current dataset size.');
end
% Use the original test flags so the performance refers to unseen samples.
test_ids = find(logical(D.is_test(:)));
if ~isequal(sort(double(M.test_indices(:))),test_ids)
    error('Model test indices do not match the current dataset is_test flags.');
end
expected_scalars = {'timewindow_ps';'beam_waist_mm'; ...
    'frequency_THz';'E_0_GV_per_m';'E0_squared_integral_A2'};
if ~isequal(cellstr(string(M.scalar_names(:))),expected_scalars)
    error('Model scalar-input ordering does not match this analysis script.');
end

%% Prepare held-out samples
% Collect the dataset and its held-out indices in a common representation.
% Only the reserved test set is evaluated here.
raw_files = {D};
raw_ids = {test_ids};
set_names = {'Held-out test'};
set_tags = {'holdout'};
sets=struct('name',{},'tag',{},'original_index',{},'theta',{}, ...
    'E',{},'Q',{},'y',{},'physical',{},'p',{});
% These are the four physical descriptors; the fifth scalar is energy.
% Keep the same ordering as the classifier's scalar input branch.
physical_fields={'timewindow_all','beam_waist_all', ...
    'frequency_all','E_0_all'};
defaults=[M.pc.T_pulse;1;M.pc.f_c;M.pc.E0];

% Extract one column of control amplitudes and physical descriptors per test
% sample, preserving the dataset's sample correspondence.
for s=1:numel(raw_files)
    R=raw_files{s}; ids=raw_ids{s}(:);
    n_file=size(R.theta_all,2);
    P=zeros(4,numel(ids));
    for j=1:4
        % A scalar physical setting is expanded to a value per sample if necessary.
        if isfield(R,physical_fields{j})
            values=double(R.(physical_fields{j}));
            if isscalar(values), values=repmat(values,n_file,1); end
            values=values(:);
            if numel(values)~=n_file
                error('%s count does not match the sample count.',physical_fields{j});
            end
            P(j,:)=values(ids)';
        else
            P(j,:)=defaults(j);
            fprintf('File %s has no %s; using %.6g.\n', ...
                set_tags{s},physical_fields{j},defaults(j));
        end
    end
    % For each selected record, reconstruct the data structure containing its
    % controls, energy, measured post-pulse charge, true label, and descriptors.
    if isempty(ids), continue; end
    sets(end+1).name=set_names{s};
    sets(end).tag=set_tags{s};
    sets(end).original_index=ids;
    sets(end).theta=double(R.theta_all(:,ids));
    sets(end).E=double(R.E_all(ids)); sets(end).E=sets(end).E(:);
    sets(end).Q=double(R.Q_mean_all(ids)); sets(end).Q=sets(end).Q(:);
    sets(end).y=sets(end).Q>=0.9 & sets(end).Q<=1.1;
    sets(end).physical=P;
    sets(end).p=zeros(numel(ids),1);
    % Check stored labels against the measured Q-based success criterion.
    if isfield(R,'labels')
        prior_label=double(R.labels(ids));
        fprintf('%s: %d labels differ from the Q-in-[0.9,1.1] criterion.\n', ...
            sets(end).name,sum(prior_label(:)~=double(sets(end).y)));
    end
    % Reject invalid control amplitudes, energy values, or measured charges.
    if any(~isfinite(sets(end).theta(:))) || ...
            any(sets(end).theta(:)<0 | sets(end).theta(:)>1) || ...
            any(~isfinite(sets(end).E)) || any(~isfinite(sets(end).Q))
        error('%s contains invalid theta, energy, or Q values.',sets(end).name);
    end
end

%% Predict using the training preprocessing
% Recover the averaging factor and input sequence length from the trained
% model rather than recomputing any fitted preprocessing parameters.
ds=double(M.ds_factor); Nt_ds=double(M.Nt_ds);
for s=1:numel(sets)
    N=numel(sets(s).y);
    [times,~,time_group]=unique(sets(s).physical(1,:)');
    % Process pulses with the same duration together and reconstruct their
    % waveforms in batches to reduce memory usage.
    for g=1:numel(times)
        group=find(time_group==g);
        for first=1:256:numel(group)
            ids=group(first:min(first+255,numel(group)));
            % Generate the envelopes using their controls and the stored configuration.
            pulse=generate_pulse(sets(s).theta(:,ids), ...
                'f_c',M.pc.f_c,'T',times(g),'Nt',M.pc.Nt_pulse, ...
                'K',M.pc.K,'E0',M.pc.E0);
            A=double(pulse.A_t);
            % Average successive groups of waveform samples and preserve their time order.
            A=A(1:Nt_ds*ds,:);
            A=single(reshape(mean(reshape(A,ds,Nt_ds,numel(ids)),1), ...
                Nt_ds,numel(ids)));
            % Standardize the waveform with the mean and standard deviation fitted on
            % the training subset. Do the same for the five scalar descriptors.
            A=single((double(A)-double(M.A_mean))/double(M.A_std));
            inputs_raw=[sets(s).physical(:,ids);sets(s).E(ids)'];
            scalar=single((inputs_raw-double(M.scalar_mean(:)))./ ...
                double(M.scalar_std(:)));
            % Format the waveforms as time-by-width-by-channel-by-batch arrays (SSCB)
            % and the scalar inputs as feature-by-batch arrays (CB).
            wave=dlarray(reshape(A,[Nt_ds 1 1 numel(ids)]),'SSCB');
            phys=dlarray(scalar,'CB');
            % Use the network's saved input names to assign each branch correctly.
            inputs=cell(1,numel(M.dlnet.InputNames));
            for j=1:numel(inputs)
                switch M.dlnet.InputNames{j}
                    case 'wave_input', inputs{j}=wave;
                    case 'scalar_input', inputs{j}=phys;
                    otherwise, error('Unknown CNN input.');
                end
            end
            % Prediction mode evaluates the fixed network without training dropout.
            logits=predict(M.dlnet,inputs{:});
            logits=double(gather(extractdata(stripdims(logits))));
            logits=logits(:);
            % Convert logits to sigmoid scores using separate formulas for positive
            % and negative logits, avoiding unnecessarily large exponential values.
            positive=logits>=0;
            score=zeros(size(logits));
            score(positive)=1./(1+exp(-logits(positive)));
            e=exp(logits(~positive)); score(~positive)=e./(1+e);
            sets(s).p(ids)=score;
        end
    end
    fprintf('%s: CNN predictions completed for %d samples.\n',sets(s).name,N);
end
% At p >= 0.5, classify the pulse as an expected success. Compare all four
% confusion counts with the metrics stored when the model was trained.
pred=sets(1).p>=0.5;
yy=sets(1).y;
if sum(pred & yy)~=M.test_metrics.true_positive || ...
        sum(pred & ~yy)~=M.test_metrics.false_positive || ...
        sum(~pred & yy)~=M.test_metrics.false_negative || ...
        sum(~pred & ~yy)~=M.test_metrics.true_negative
    error('Recomputed held-out metrics differ from the saved classifier results.');
else
    fprintf('Recomputed held-out classification counts match the saved training results.\n');
end


%% Prepare data for plotting
% Collect the test energy, CNN score, true success label and threshold in
% one structure for the paper's plot scripts.
cnn_test_results = struct();
cnn_test_results.energy = double(sets(1).E(:));
cnn_test_results.score = double(sets(1).p(:));
cnn_test_results.true_success = logical(sets(1).y(:));
cnn_test_results.threshold = 0.5;

% Rows correspond to true LLG outcomes and columns to CNN classifications.
% Both use the order [success, failure]; diagonal entries are correct.
plot_true = cnn_test_results.true_success;
plot_predicted = cnn_test_results.score >= cnn_test_results.threshold;
cnn_test_results.count_matrix = [ ...
    sum(plot_true & plot_predicted), sum(plot_true & ~plot_predicted); ...
    sum(~plot_true & plot_predicted), sum(~plot_true & ~plot_predicted)];

fprintf('Held-out results prepared for plot_cnn_confusion and plot_cnn_performance_bc.\n');
