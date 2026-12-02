%% pchip_dlarray.m
% Construct the continuous pulse envelope A(t) from discrete control
% amplitudes using piecewise cubic Hermite interpolation (PCHIP).
%
% This function is called by generate_pulse.m to interpolate individual
% pulse envelopes and supports automatic differentiation with respect
% to the control amplitudes.
%
% Inputs:
%   a_full - Complete vector of control amplitudes, obtained by
%            adding two zero-valued endpoints to the adjustable
%            envelope amplitudes theta in generate_pulse.m:
%            a_full = [0; theta; 0].
%
%   ctrl_t - Time coordinates of the control points (ps),
%            arranged in strictly increasing order.
%
%   t      - Time samples at which the envelope is evaluated (ps),
%            within the range of ctrl_t.
%
% Output:
%   A_t    - Interpolated dimensionless pulse envelope A(t).

function A_t = pchip_dlarray(a_full, ctrl_t, t)

% Number of control points and envelope samples.
K  = numel(ctrl_t);
Nt = numel(t);

% Calculate the time intervals between adjacent control points.
h = diff(ctrl_t);


%% Calculate slopes between adjacent control points

% The slope between control points k and k+1 is given by
% (a_full(k+1) - a_full(k)) / h(k).
% Construct a matrix D to calculate all these slopes
% through a single matrix multiplication.

D = zeros(K-1, K);

for k = 1:K-1
    D(k, k)   = -1 / h(k);
    D(k, k+1) =  1 / h(k);
end

delta = D * a_full;


%% Calculate the slope at each control point

% The previous step calculates the slope of the straight line
% connecting each pair of adjacent control points.
% Here, we estimate the instantaneous slope dA/dt at each
% control point using a weighted harmonic mean of the slopes
% on its two sides, with separate formulas for the endpoints.
% These instantaneous slopes allow adjacent cubic segments
% to join smoothly at the control points.

% Small numerical offset to reduce the risk of division by zero.
eps_safe = 1e-12;


%% Calculate the slopes at the two endpoints

% Unlike an interior control point, an endpoint has neighboring
% control points on only one side. Its derivative is therefore
% estimated from the two nearest inter-control slopes.

if K >= 3

    % Slopes of the first two intervals.
    d1 = delta(1);
    d2 = delta(2);

    % Estimate the derivative at the first control point using
    % a quadratic curve through the first three control points.
    m1_raw = ((2*h(1) + h(2))*d1 - h(1)*d2) / (h(1) + h(2));

    % Check whether the estimated derivative and the slope of
    % the first interval have the same sign.
    pp = m1_raw * d1;

    % Approximately retain the estimated derivative if the signs agree.
    % Otherwise, set it to zero to avoid an unintended
    % change in the direction of the interpolated curve.
    m1 = m1_raw * (max(0,pp) / ...
        (max(0,pp) + max(0,-pp) + eps_safe));

    % Slopes of the last two intervals.
    dL   = delta(end);
    dLm1 = delta(end-1);

    % Apply the corresponding procedure at the last control point.
    mK_raw = ((2*h(end) + h(end-1))*dL - ...
        h(end)*dLm1) / (h(end) + h(end-1));

    pp = mK_raw * dL;

    mK = mK_raw * (max(0,pp) / ...
        (max(0,pp) + max(0,-pp) + eps_safe));

else

    % With only two control points, the interpolation is linear.
    % Both endpoint derivatives equal the slope between them.
    m1 = delta(1);
    mK = delta(end);

end


%% Calculate the slopes at the interior control points

% Each interior control point has two neighboring intervals.
% Extract the slopes immediately to its left and right.
d_l = delta(1:end-1);
d_r = delta(2:end);

% Calculate the weights from the lengths of the two intervals.
% For uniformly spaced control points, the two weights are equal.
w1 = 2*h(2:end) + h(1:end-1);
w2 = h(2:end) + 2*h(1:end-1);

% Estimate the local derivative using a weighted harmonic mean.
% For neighboring slopes of the same sign, the harmonic mean
% gives greater influence to the smaller slope magnitude,
% helping to prevent excessive oscillations between control points.
m_harm = (w1 + w2) ./ ...
    (w1./(d_l + eps_safe) + w2./(d_r + eps_safe));

% If the neighboring slopes have opposite signs, the control
% point is a local maximum or minimum of the envelope.
prod = d_l .* d_r;

% Construct a factor that approaches one when both slopes
% have the same nonzero sign and is zero otherwise.
ind = max(0, prod) ./ ...
    (max(0,prod) + max(0,-prod) + eps_safe);

% Suppress the derivative at local extrema and at control
% points adjacent to horizontal intervals, preserving the
% local shape of the envelope.
m_inner = m_harm .* ind;


%% Collect all control-point derivatives

% Arrange the first endpoint, interior, and last endpoint
% derivatives in chronological order.
m = [m1; m_inner; mK];


%% Construct the interpolated pulse envelope

% Each cubic segment is determined by the envelope amplitudes
% and derivatives at its two bounding control points.
% Evaluate these segments at all requested time samples t.

% Identify the control-point interval containing each time sample.
% For example, bin_idx(i) = k means that t(i) belongs to the
% interval between ctrl_t(k) and ctrl_t(k+1).
bin_idx = discretize(t, ctrl_t);
bin_idx(isnan(bin_idx)) = K - 1;
bin_idx = min(bin_idx, K - 1);

% Construct selection matrices to identify the left and right
% control points associated with each time sample.
% Each row contains a single nonzero entry equal to one.
S_L = sparse(1:Nt, bin_idx,     1, Nt, K);
S_R = sparse(1:Nt, bin_idx + 1, 1, Nt, K);

% Extract the envelope amplitudes at the two bounding control points.
a_L = S_L * a_full;
a_R = S_R * a_full;

% Extract the instantaneous derivatives at the same control points.
m_L = S_L * m;
m_R = S_R * m;

% Determine the duration of the interval containing each time sample.
h_bin = h(bin_idx);

% Introduce a dimensionless local time coordinate within each interval.
% s = 0 corresponds to the left control point.
% s = 1 corresponds to the right control point.
s = (t - ctrl_t(bin_idx)) ./ h_bin;

% Cubic Hermite basis functions.
% h00 and h01 determine the contributions from the left and
% right envelope amplitudes, respectively.
% h10 and h11 determine the contributions from the left and
% right derivatives, respectively.
h00 =  2*s.^3 - 3*s.^2 + 1;
h10 =      s.^3 - 2*s.^2 + s;
h01 = -2*s.^3 + 3*s.^2;
h11 =      s.^3 -     s.^2;

% Combine the endpoint amplitudes and derivatives to evaluate
% the cubic polynomial at each time sample.
% The derivatives are multiplied by h_bin to account for the
% transformation from physical time t to dimensionless time s.
%
% The resulting envelope passes through all control points
% and has continuous first derivatives between adjacent segments.
A_t = h00 .* a_L + h10 .* h_bin .* m_L ...
    + h01 .* a_R + h11 .* h_bin .* m_R;

end