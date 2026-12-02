%% check_skyrmion.m
% Determine whether skyrmion writing is successful based on
% the topological charge recorded after the optical pulse.
%
% Classify the post-pulse magnetic response from the recorded charge.
% Only records with t_history > pulse_end are included.
% Success means the mean charge lies in the closed interval [0.9,1.1].
% The standard deviation is returned as a diagnostic, not a success condition.

% Inputs: Q_history contains the dimensionless total topological charge at
% each saved time; t_history contains those times in ps; pulse_end is T in ps.
% Outputs: has_skyrmion is the binary writing label, Q_mean_last is the
% post-pulse mean, and Q_std_last measures variation in that interval.
function [has_skyrmion, Q_mean_last, Q_std_last] = check_skyrmion(Q_history, t_history, pulse_end)

% Require one charge value for every recorded time.
if numel(Q_history) ~= numel(t_history)
    error('Q_history and t_history must have equal lengths.');
end
% Use a strict time inequality: a sample labeled exactly at the end of
% the pulse is excluded from this post-pulse diagnostic.
post_mask = t_history > pulse_end;
% At least two records are required to calculate the post-pulse statistics.
if nnz(post_mask) < 2
    error('At least two post-pulse samples are required; extend t_max or sample more often.');
end
% Extract only the magnetic response recorded after the field is removed.
Q_last = Q_history(post_mask);

% The mean determines whether a Q = 1 texture remains after the pulse.
% The standard deviation quantifies temporal variation in the saved charges.
Q_mean_last = mean(Q_last);
Q_std_last  = std(Q_last);

% Use the inclusive tolerance around Q = 1 as the sole success criterion.
has_skyrmion = double(Q_mean_last >= 0.9 && Q_mean_last <= 1.1);
end
