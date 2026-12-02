%% run_demo.m
% =========================================================================
% Optically driven magnetization dynamics and video visualization
%
% This script:
%   1. Defines the magnetic system and two optical pulses.
%   2. Integrates the Landau-Lifshitz-Gilbert (LLG) equation.
%   3. Stores selected magnetization and optical-field snapshots.
%   4. Calculates the total and radially accumulated topological charge.
%   5. Renders the stored snapshots and writes an MP4 video.
%
% Units:
%   Position                  mm
%   Time                      ps
%   Electric-field scale      GV/m
%   Magnetic field            T
%   Exchange stiffness        J/m
%   Saturation magnetization  A/m
%
% Requirements:
%   - MATLAB with Symbolic Math Toolbox for laguerreL.
%   - A graphics environment supporting figure rendering and getframe.
%   - MPEG-4 support for VideoWriter.
%
% Output:
%   - A timestamped MP4 file in the current folder.
%   - Numerical arrays retained in the script workspace.
% =========================================================================

clear;
clc;
close all;

fprintf('=========================================================\n');
fprintf(' Starting magnetization simulation with optical pulses.\n');
fprintf('=========================================================\n');


%% 1. Configuration parameters
% All physical, numerical, and beam parameters are defined in
% local_get_quick_config near the end of this file.

cfg = local_get_quick_config();


%% 2. Spatial grid and initial magnetization
% Transposing the meshgrid arrays makes the first array dimension follow x
% and the second dimension follow y.

x_vec = linspace(cfg.x_range(1), cfg.x_range(2), cfg.grid_num);
y_vec = linspace(cfg.y_range(1), cfg.y_range(2), cfg.grid_num);

[xv, yv] = meshgrid(x_vec, y_vec);

xv = xv';
yv = yv';

zv = zeros(size(xv));

dx = abs(xv(2,1) - xv(1,1));
dy = abs(yv(1,2) - yv(1,1));

[Nx, Ny] = size(xv);

% M_current stores the three components of the unit magnetization.
% The initial state is uniformly magnetized along the negative z direction.

M_current = zeros(Nx, Ny, 3);
M_current(:,:,3) = -1.0;

dt = cfg.dt;

time_steps = round((cfg.t_max - cfg.t_start) / dt);
save_stride = cfg.save_interval;

% Allocate arrays for the stored snapshots.
total_saved_frames = floor(time_steps / save_stride) + 1;


%% 3. Optical-beam settings
% Each structure collects the parameters needed to evaluate one beam.
% GaussPulseSet selects the Gaussian temporal envelope.

opt1 = struct( ...
    'freq', cfg.freq_1, ...
    'E0', cfg.E0_1, ...
    'w0', cfg.w0_1, ...
    'n', cfg.n_1, ...
    'phi0_t', cfg.phi0_t_1, ...
    'phi0_xy', cfg.phi0_xy_1, ...
    'p', cfg.p_1, ...
    'l', cfg.l_1, ...
    's', cfg.s_1, ...
    'c', cfg.c, ...
    'time_evolute', cfg.time_evolute, ...
    'GaussPulseSet', true, ...
    't_Gauss_center', cfg.t_Gauss_center_1, ...
    't_Gauss_width', cfg.t_Gauss_width_1);

opt2 = struct( ...
    'freq', cfg.freq_2, ...
    'E0', cfg.E0_2, ...
    'w0', cfg.w0_2, ...
    'n', cfg.n_2, ...
    'phi0_t', cfg.phi0_t_2, ...
    'phi0_xy', cfg.phi0_xy_2, ...
    'p', cfg.p_2, ...
    'l', cfg.l_2, ...
    's', cfg.s_2, ...
    'c', cfg.c, ...
    'time_evolute', cfg.time_evolute, ...
    'GaussPulseSet', true, ...
    't_Gauss_center', cfg.t_Gauss_center_2, ...
    't_Gauss_width', cfg.t_Gauss_width_2);

%% 4. Prepare radial intervals for the enclosed topological charge
% We calculate how much topological charge is enclosed within a circle
% centered on the beam axis as the circle radius increases.
%
% The solid-angle calculation below provides the charge of each grid cell.
% To assign a radial position to a cell, we use the distance from its
% lower-left corner to the beam center.
%
% Divide these distances into 100 radial intervals.
% For each snapshot, sum the cell charges within each interval, then add
% the interval totals from the smallest radius outward.
% This gives the accumulated charge enclosed up to each interval's outer
% edge. The plotting convention places these values at the
% interval centers.

x_skD = x_vec(1:end-1);
y_skD = y_vec(1:end-1);

[Xg, Yg] = meshgrid(x_skD, y_skD);

Xg = Xg' - cfg.xc;
Yg = Yg' - cfg.yc;

Rg = sqrt(Xg.^2 + Yg.^2);

n_rbins = 100;

r_grid_max = max(Rg(:));

% Divide the radial range into n_rbins equal-width intervals.
% Each interval represents a circular ring around the beam center.
% We need n_rbins + 1 boundaries to define n_rbins intervals.
% Extend the outer boundary by 0.1% to include the most distant grid cells.
r_edges = linspace(0, r_grid_max * 1.001, n_rbins + 1);

% Calculate the midpoint of each interval for the horizontal plot axis.
% For example, an interval from 1 to 2 mm has a midpoint of 1.5 mm.
r_ctrs = 0.5 * (r_edges(1:end-1) + r_edges(2:end));

% Rg contains the distance from each cell's representative position to the
% beam center. Rg(:) arranges these distances into a single column.
% Assign each distance an interval number from 1 to n_rbins.
% These numbers allow the cell charges to be grouped by radius later.
bin_idx = discretize(Rg(:), r_edges);

% A distance outside the defined intervals receives NaN instead of a number.
% Assign any such entry to the outermost interval.
bin_idx(isnan(bin_idx)) = n_rbins;

%% 5. Allocate stored snapshots and time histories
% Numerical integration uses double precision.
% Stored spatial snapshots use single precision to reduce memory usage.
%
% saved_skDens contains the integrated charge contribution of each cell,
% rather than a charge density per unit area.

fprintf('\n---> [Phase 1/2] Starting physics calculation... \n');

t_start_sim = tic;

saved_M = zeros(Nx, Ny, 3, total_saved_frames, 'single');

saved_Bx = zeros(Nx, Ny, total_saved_frames, 'single');
saved_By = zeros(Nx, Ny, total_saved_frames, 'single');
saved_Bz = zeros(Nx, Ny, total_saved_frames, 'single');

saved_skDens = zeros(Nx-1, Ny-1, total_saved_frames, 'single');
saved_Qrad = zeros(n_rbins, total_saved_frames, 'single');

t_history = zeros(1, total_saved_frames);

I1_history = zeros(1, total_saved_frames);
I2_history = zeros(1, total_saved_frames);

Q_history = zeros(1, total_saved_frames);


%% 6. Precompute the fixed spatial fields
% The spatial LG amplitudes do not change during the simulation.
% Their temporal dependence is applied separately inside the time loop.

[u_spatial_1, w_angular_1] = local_precompute_LG_spatial( ...
    xv, yv, zv, cfg, opt1);

[u_spatial_2, w_angular_2] = local_precompute_LG_spatial( ...
    xv, yv, zv, cfg, opt2);

% Integrate the squared complex spatial amplitude of each beam.
% Multiplication by the squared temporal envelope gives the independent
% beam-strength curves used by the visualization.
% These quantities are not converted to SI optical intensity.

dA = dx * dy;

int_u2_1 = sum(abs(u_spatial_1(:)).^2) * dA;
int_u2_2 = sum(abs(u_spatial_2(:)).^2) * dA;

fprintf( ...
    ' [Intensity] ∫|u1|² dA = %.4e,  ∫|u2|² dA = %.4e\n', ...
    int_u2_1, int_u2_2);

B_ext_const = reshape( ...
    cfg.B_ext_magnitude * cfg.B_ext_direction, [1, 1, 3]);

% Count the snapshots stored so far.
% Start at zero because no snapshots have been stored yet.
% Increase this counter by one whenever a snapshot is saved.
save_idx = 0;

% Used to update the progress message.
last_chars_len = 0;


%% 7. Integrate the magnetization dynamics
% At each step:
%   1. Evaluate the two optical magnetic fields.
%   2. Add the optical fields and any static external field, if present.
%   3. Add exchange and optional anisotropy contributions.
%   4. Advance the LLG equation and normalize the magnetization.
%   5. Store selected snapshots and calculated quantities.

for step = 1:time_steps

    current_time = cfg.t_start + (step - 1) * dt;

    [Bx1, By1, Bz1] = local_compute_laser_B_fields_fast( ...
        xv, yv, current_time, cfg, opt1, ...
        u_spatial_1, w_angular_1);

    [Bx2, By2, Bz2] = local_compute_laser_B_fields_fast( ...
        xv, yv, current_time, cfg, opt2, ...
        u_spatial_2, w_angular_2);

    % Superpose the magnetic-field components before updating M.
    Bx = Bx1 + Bx2;
    By = By1 + By2;
    Bz = Bz1 + Bz2;

    B_ext_field = zeros(Nx, Ny, 3);

    B_ext_field(:,:,1) = Bx;
    B_ext_field(:,:,2) = By;
    B_ext_field(:,:,3) = Bz;

    B_ext_field = B_ext_field + B_ext_const;

    % Calculate the effective magnetic field from exchange, the applied field,
    % and anisotropy if present.
    B_eff = local_build_B_eff_fast( ...
    M_current, cfg.c_ex, dx, B_ext_field, ...
    cfg.c_ani, cfg.uhat);

    M_current = local_llg_step_fast( ...
        M_current, B_eff, cfg.alpha, dt, cfg.gamma);

    % The snapshot-selection condition.
    if mod(step-1, save_stride) == 0 || step == time_steps

        save_idx = save_idx + 1;

        saved_M(:,:,:,save_idx) = M_current;

        saved_Bx(:,:,save_idx) = Bx;
        saved_By(:,:,save_idx) = By;
        saved_Bz(:,:,save_idx) = Bz;

        [omega_val, Q_val] = ...
            local_skyrmion_density_and_Q(M_current);

        saved_skDens(:,:,save_idx) = omega_val;

        % Arrange the cell charges into a single column.
        w_flat = omega_val(:);
        
        % Add the charges of all cells belonging to each radial ring.
        q_per_bin = accumarray( ...
            bin_idx, w_flat, [n_rbins, 1]);
        
        % Add the ring charges from the center outward and save the result.
        saved_Qrad(:, save_idx) = cumsum(q_per_bin);

        % Independent beam-strength indicators:
        % spatial integral multiplied by the squared temporal envelope.
        env1 = local_time_envelope(current_time, cfg, opt1);
        env2 = local_time_envelope(current_time, cfg, opt2);

        I1_val = env1^2 * int_u2_1;
        I2_val = env2^2 * int_u2_2;

        t_history(save_idx) = current_time;

        I1_history(save_idx) = I1_val;
        I2_history(save_idx) = I2_val;

        Q_history(save_idx) = Q_val;
    end

    % Update the command-window progress display.
    if mod(step, 100) == 0 || step == time_steps

        elapsed_time = toc(t_start_sim);
        progress = step / time_steps;

        eta_time = (elapsed_time / progress) - elapsed_time;

        fprintf(repmat('\b', 1, last_chars_len));

        bar_len = 20;
        filled_len = round(progress * bar_len);

        prog_bar = [ ...
            repmat('=', 1, filled_len), ...
            repmat('-', 1, bar_len - filled_len)];

        progress_msg = sprintf( ...
            [' Progress: [%s] %5.1f%% | Step: %d/%d | ' ...
             'Time: %.1fps/%.1fps | Q=%.3f | ETA: %.1fs'], ...
            prog_bar, progress * 100, step, time_steps, ...
            current_time, cfg.t_max, ...
            Q_history(max(1,save_idx)), eta_time);

        fprintf('%s', progress_msg);

        last_chars_len = length(progress_msg);
    end
end

fprintf( ...
    ['\n---> Calculation Complete! Elapsed time: %.2f s. ' ...
     'Total saved frames: %d.\n'], ...
    toc(t_start_sim), save_idx);


%% 8. Display limits
% Set the color scales for the magnetic-field and topological-charge maps.

by_lim = max(abs([min(saved_By(:)), max(saved_By(:))]));

if by_lim == 0
    by_lim = 1e-3;
end

bz_lim = max(abs([min(saved_Bz(:)), max(saved_Bz(:))]));

if bz_lim == 0
    bz_lim = 1e-3;
end

abs_skD = abs(saved_skDens(:));
max_skD = max(abs_skD);

if max_skD <= 0

    skD_lim = 1e-3;

else

    sorted_abs = sort(abs_skD);
    n_v = numel(sorted_abs);

    idx90 = max(1, round(0.90 * n_v));

    skD_lim = sorted_abs(idx90);
    skD_lim = min(skD_lim, max_skD / 2);
    skD_lim = max(skD_lim, max_skD / 15);

    if skD_lim <= 0
        skD_lim = max_skD;
    end
end

% Determine a fixed vertical range for the radial-charge panel.
Qr_all = saved_Qrad(:);

Qr_lo_data = min([Qr_all; 0]);
Qr_hi_data = max([Qr_all; 0]);

Qr_span = Qr_hi_data - Qr_lo_data;

if Qr_span < 0.1
    Qr_span = 0.2;
end

Qr_lo_lim = Qr_lo_data - 0.06 * Qr_span;
Qr_hi_lim = Qr_hi_data + 0.06 * Qr_span;


%% 9. Video writer and figure
% Render the stored simulation results without advancing the LLG equation.
% The timestamp prevents ordinary consecutive runs from using the same
% output filename.

fprintf( ...
    '\n---> [Phase 2/2] Initializing Visual Engine and Video Writer...\n');

timestamp = datestr(now, 'yyyymmdd_HHMMSS');

video_filename = sprintf( ...
    'Micromagnetic_Laser_Dynamics_%s.mp4', timestamp);

v_writer = VideoWriter(video_filename, 'MPEG-4');

v_writer.FrameRate = 60;
v_writer.Quality = 100;

open(v_writer);

fprintf(' Video file opened for output: %s\n', video_filename);

bg_color = [1.0 1.0 1.0];
custom_cmap = local_create_art_colormap();

fig_main = figure( ...
    'Name', 'Optically Driven Magnetization Dynamics', ...
    'Position', [20, 30, 1720, 880], ...
    'Color', bg_color);

%% 10. Diagnostic-panel layout
% The six panels on the left display:
%   - Cell topological charge.
%   - Independent beam-strength histories.
%   - Optical By.
%   - Total topological charge.
%   - Optical Bz.
%   - The out-of-plane magnetization.

ax_skDens = axes('Position', [0.030, 0.71, 0.075, 0.20]);
ax_monI = axes('Position', [0.190, 0.71, 0.075, 0.20]);

ax_By = axes('Position', [0.030, 0.39, 0.075, 0.20]);
ax_monQ = axes('Position', [0.190, 0.39, 0.075, 0.20]);

ax_Bz = axes('Position', [0.030, 0.07, 0.075, 0.20]);
ax_proj2D = axes('Position', [0.190, 0.07, 0.075, 0.20]);

AXIS_FONTSIZE = 14;
TXT_INTERP = 'latex';

sub_axes = [ ...
    ax_skDens, ax_By, ax_Bz, ax_monI, ax_monQ, ax_proj2D];

for ax = sub_axes

    ax.Color = [0.98 0.98 0.99];

    ax.XColor = [0.3 0.3 0.35];
    ax.YColor = [0.3 0.3 0.35];

    ax.LineWidth = 0.8;

    ax.GridColor = [0.85 0.85 0.90];
    ax.GridAlpha = 0.6;

    ax.Box = 'on';
    ax.FontSize = AXIS_FONTSIZE;
    ax.TickLabelInterpreter = TXT_INTERP;
end


%% 11. Cell topological-charge panel

h_skDens = imagesc( ...
    ax_skDens, x_skD, y_skD, saved_skDens(:,:,1)');

set(ax_skDens, 'YDir', 'normal');

title(ax_skDens, '$\omega\,/\,4\pi$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlabel(ax_skDens, '$X\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

ylabel(ax_skDens, '$Y\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

axis(ax_skDens, 'square');

colormap(ax_skDens, custom_cmap);
caxis(ax_skDens, [-skD_lim, skD_lim]);

ax_skDens.XTick = [cfg.x_range(1), 0, cfg.x_range(2)];
ax_skDens.YTick = [cfg.y_range(1), 0, cfg.y_range(2)];

cb_skD = colorbar(ax_skDens, 'Location', 'eastoutside');

cb_skD.TickLabelInterpreter = TXT_INTERP;
cb_skD.FontSize = AXIS_FONTSIZE;

cb_skD.Ticks = [-skD_lim, 0, skD_lim];

cb_skD.TickLabels = { ...
    sprintf('%.1e', -skD_lim), ...
    '0', ...
    sprintf('%.1e', skD_lim)};

cb_skD.Label.Interpreter = TXT_INTERP;
cb_skD.Label.String = '$\omega\,/\,4\pi$';
cb_skD.Label.FontSize = AXIS_FONTSIZE;


%% 12. Transverse magnetic-field panel

h_By = imagesc(ax_By, x_vec, y_vec, saved_By(:,:,1)');

set(ax_By, 'YDir', 'normal');

title(ax_By, '$B_{y}\,\mathrm{Field}$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlabel(ax_By, '$X\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

ylabel(ax_By, '$Y\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

axis(ax_By, 'square');

colormap(ax_By, custom_cmap);
caxis(ax_By, [-by_lim, by_lim]);

cb_by = colorbar(ax_By, 'Location', 'eastoutside');

cb_by.TickLabelInterpreter = TXT_INTERP;
cb_by.FontSize = AXIS_FONTSIZE;

cb_by.Label.Interpreter = TXT_INTERP;
cb_by.Label.String = '$B_{y}\,(\mathrm{T})$';
cb_by.Label.FontSize = AXIS_FONTSIZE;


%% 13. Longitudinal magnetic-field panel

h_Bz = imagesc(ax_Bz, x_vec, y_vec, saved_Bz(:,:,1)');

set(ax_Bz, 'YDir', 'normal');

title(ax_Bz, '$B_{z}\,\mathrm{Field}$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlabel(ax_Bz, '$X\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

ylabel(ax_Bz, '$Y\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

axis(ax_Bz, 'square');

colormap(ax_Bz, custom_cmap);
caxis(ax_Bz, [-bz_lim, bz_lim]);

cb_bz = colorbar(ax_Bz, 'Location', 'eastoutside');

cb_bz.TickLabelInterpreter = TXT_INTERP;
cb_bz.FontSize = AXIS_FONTSIZE;

cb_bz.Label.Interpreter = TXT_INTERP;
cb_bz.Label.String = '$B_{z}\,(\mathrm{T})$';
cb_bz.Label.FontSize = AXIS_FONTSIZE;


%% 14. Out-of-plane magnetization panel

h_proj2D = imagesc( ...
    ax_proj2D, x_vec, y_vec, saved_M(:,:,3,1)');

set(ax_proj2D, 'YDir', 'normal');

title(ax_proj2D, '$M_{z}\,\mathrm{Projection}$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlabel(ax_proj2D, '$X\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

ylabel(ax_proj2D, '$Y\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

axis(ax_proj2D, 'square');

colormap(ax_proj2D, custom_cmap);
caxis(ax_proj2D, [-1, 1]);

cb_proj = colorbar(ax_proj2D, 'Location', 'eastoutside');

cb_proj.TickLabelInterpreter = TXT_INTERP;
cb_proj.FontSize = AXIS_FONTSIZE;

cb_proj.Label.Interpreter = TXT_INTERP;
cb_proj.Label.String = '$M_{z}\,/\,M_{s}$';
cb_proj.Label.FontSize = AXIS_FONTSIZE;


%% 15. Independent beam-strength histories

hold(ax_monI, 'on');
grid(ax_monI, 'on');

color_beam1 = [0.85 0.22 0.12];
color_beam2 = [0.11 0.40 0.82];

h_plot_I1 = plot( ...
    ax_monI, t_history(1), I1_history(1), ...
    'Color', color_beam1, ...
    'LineWidth', 1.8, ...
    'DisplayName', 'Beam 1');

h_plot_I2 = plot( ...
    ax_monI, t_history(1), I2_history(1), ...
    'Color', color_beam2, ...
    'LineWidth', 1.8, ...
    'DisplayName', 'Beam 2');

xlabel(ax_monI, '$t\,(\mathrm{ps})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

ylabel(ax_monI, '$\int |E|^{2}\,dA$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlim(ax_monI, [cfg.t_start, cfg.t_max]);

max_I = max([I1_history, I2_history, 1e-5]);

ylim(ax_monI, [0, max_I * 1.3]);

title(ax_monI, '$\mathrm{Beam\;Intensities}$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

leg_I = legend(ax_monI, '$I_{1}$', '$I_{2}$', ...
    'Interpreter', TXT_INTERP, ...
    'Location', 'northeast', ...
    'FontSize', 10);

leg_I.Box = 'on';
leg_I.EdgeColor = [0.8 0.8 0.8];
leg_I.Color = [1 1 1];

% Shorten the line samples inside the compact legend.
leg_I.ItemTokenSize = [16, 12];


%% 16. Total topological-charge history

hold(ax_monQ, 'on');
grid(ax_monQ, 'on');

h_plot_Q = plot( ...
    ax_monQ, t_history(1), Q_history(1), '-o', ...
    'Color', [0.85 0.25 0.20], ...
    'LineWidth', 1.5, ...
    'MarkerSize', 2.5, ...
    'MarkerFaceColor', [0.85 0.25 0.20]);

xlabel(ax_monQ, '$t\,(\mathrm{ps})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

ylabel(ax_monQ, '$Q$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlim(ax_monQ, [cfg.t_start, cfg.t_max]);

Q_min_data = min(Q_history);
Q_max_data = max(Q_history);

Q_span = Q_max_data - Q_min_data;

if Q_span < 0.1

    Q_center = (Q_max_data + Q_min_data) / 2;

    Q_lo = Q_center - 0.1;
    Q_hi = Q_center + 0.1;

else

    Q_lo = Q_min_data - 0.08 * Q_span;
    Q_hi = Q_max_data + 0.08 * Q_span;

end

ylim(ax_monQ, [Q_lo, Q_hi]);

if Q_lo <= 1.0 && Q_hi >= 1.0

    yline(ax_monQ, 1.0, '--', ...
        'Color', [0.5 0.5 0.5], ...
        'LineWidth', 0.8);

end

title(ax_monQ, '$\mathrm{Skyrmion\;Number}\;\,Q(t)$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');


%% 17. Main three-dimensional magnetization view
% Arrow directions represent the local magnetization.
% Colors represent the out-of-plane magnetization.
% Arrow scaling, transparency, and halos are visual effects only.

ax_M = axes('Position', [0.29, 0.23, 0.64, 0.62]);

ax_M.Color = bg_color;

ax_M.XColor = [0.4 0.4 0.4];
ax_M.YColor = [0.4 0.4 0.4];
ax_M.ZColor = [0.4 0.4 0.4];

grid(ax_M, 'on');
hold(ax_M, 'on');

ax_M.GridColor = [0.85 0.85 0.85];
ax_M.GridAlpha = 0.4;

xlim(ax_M, [cfg.x_range(1), cfg.x_range(2)]);
ylim(ax_M, [cfg.y_range(1), cfg.y_range(2)]);
zlim(ax_M, [-0.5, 1.2]);

camproj(ax_M, 'perspective');
view(ax_M, 38, 22);
camva(ax_M, 11);

axis(ax_M, 'equal');

ax_M.Clipping = 'off';
ax_M.FontSize = AXIS_FONTSIZE;
ax_M.TickLabelInterpreter = TXT_INTERP;

zticks(ax_M, []);
ax_M.ZAxis.Visible = 'off';

h_xl = xlabel(ax_M, '$X\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

h_yl = ylabel(ax_M, '$Y\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE);

drawnow;

x_mid = (cfg.x_range(1) + cfg.x_range(2)) / 2;
y_mid = (cfg.y_range(1) + cfg.y_range(2)) / 2;

x_min = cfg.x_range(1);
y_min = cfg.y_range(1);

set(h_xl, ...
    'Position', [x_mid, y_min - 1, -0.52], ...
    'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'top');

set(h_yl, ...
    'Position', [x_min + 5.7, y_mid, -0.52], ...
    'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'top');

colormap(ax_M, custom_cmap);
caxis(ax_M, [-1, 1]);

cb = colorbar(ax_M, ...
    'Color', [0.2 0.2 0.2], ...
    'LineWidth', 0.9);

cb.Position = [0.945, 0.34, 0.012, 0.41];

cb.TickLabelInterpreter = TXT_INTERP;
cb.FontSize = AXIS_FONTSIZE;

cb.Label.Interpreter = TXT_INTERP;
cb.Label.String = '$M_{z}\,/\,M_{s}$';
cb.Label.FontSize = AXIS_FONTSIZE;

delete(findobj(ax_M, 'Type', 'light'));

light_key = light(ax_M, ...
    'Position', [15, -12, 18], ...
    'Style', 'local', ...
    'Color', [1.00 0.98 0.92]);

light_fill = light(ax_M, ...
    'Position', [-15, 12, -2], ...
    'Style', 'local', ...
    'Color', [0.75 0.82 0.95]);

lighting(ax_M, 'phong');
material(ax_M, [0.65 0.45 0.40, 28, 0.6]);

status_txt = title(ax_M, '', ...
    'Color', [0.1 0.1 0.1], ...
    'FontSize', AXIS_FONTSIZE, ...
    'Interpreter', TXT_INTERP);


%% 18. Radially accumulated topological-charge panel

ax_QR = axes('Position', [0.35, 0.10, 0.64, 0.12]);

ax_QR.Color = [0.98 0.98 0.99];

ax_QR.XColor = [0.3 0.3 0.35];
ax_QR.YColor = [0.3 0.3 0.35];

ax_QR.LineWidth = 0.8;

ax_QR.GridColor = [0.85 0.85 0.90];
ax_QR.GridAlpha = 0.6;

ax_QR.Box = 'on';
ax_QR.FontSize = AXIS_FONTSIZE;
ax_QR.TickLabelInterpreter = TXT_INTERP;

hold(ax_QR, 'on');
grid(ax_QR, 'on');

h_plot_QR = plot( ...
    ax_QR, r_ctrs, saved_Qrad(:, 1), ...
    'Color', [0.15 0.55 0.25], ...
    'LineWidth', 1.8);

if Qr_lo_lim <= 0 && Qr_hi_lim >= 0

    yline(ax_QR, 0, '-', ...
        'Color', [0.7 0.7 0.7], ...
        'LineWidth', 0.6);

end

if Qr_lo_lim <= 1 && Qr_hi_lim >= 1

    yline(ax_QR, 1, '--', ...
        'Color', [0.5 0.5 0.5], ...
        'LineWidth', 0.8);

end

xlabel(ax_QR, '$\rho\,(\mathrm{mm})$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

ylabel(ax_QR, '$Q_{\mathrm{enc}}(\rho)$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');

xlim(ax_QR, [0, r_grid_max]);
ylim(ax_QR, [Qr_lo_lim, Qr_hi_lim]);

title(ax_QR, '$\mathrm{Cumulative\;Skyrmion\;Number\;vs\;Radius}$', ...
    'Interpreter', TXT_INTERP, ...
    'FontSize', AXIS_FONTSIZE, ...
    'Color', 'k');


%% 19. Parameter summary above the main view
% This panel displays the simulation settings and beam parameters.

ax_param_board = axes( ...
    'Position', [0.29, 0.70, 0.64, 0.26], ...
    'Color', 'none', ...
    'XColor', 'none', ...
    'YColor', 'none', ...
    'Box', 'off');

axis(ax_param_board, [0 1 0 1]);

set(ax_param_board, 'XTick', [], 'YTick', []);

line_spacing = 2;
param_fontsize = 14;

board_h_frac = 0.26;
fig_h_px = 880;

one_line_h_axes = ...
    (param_fontsize * 1.2 * 96/72) / (board_h_frac * fig_h_px);

line_gap_axes = line_spacing * one_line_h_axes;

y_top = 0.90;
y_vec = y_top - (0:3) * line_gap_axes;

x_txt = 0.11;

sci_tex = @(v) local_num_to_sci_tex(v);

str_line1 = sprintf( ...
    ['$\\mathrm{Mesh\\;Grid:}\\;\\,N_{x} = N_{y} = %d,\\;\\,' ...
     '\\mathrm{Range} = [%.1f, %.1f]\\,\\mathrm{mm},\\;\\,' ...
     'd_{x} = %.3f\\,\\mathrm{mm},\\;\\,dt = %.2f\\,\\mathrm{ps},\\;\\,' ...
     't_{\\mathrm{max}} = %.1f\\,\\mathrm{ps}$'], ...
    cfg.grid_num, cfg.x_range(1), cfg.x_range(2), ...
    dx, cfg.dt, cfg.t_max);

str_line2 = sprintf( ...
    ['$\\mathrm{LLG:}\\;\\,\\frac{d\\mathbf{M}}{dt} = -\\frac{\\gamma}{1+\\alpha^2}\\,[\\mathbf{M}\\times\\mathbf{B}_{\\mathrm{eff}} ' ...
     '+ \\alpha\\,\\mathbf{M}\\times(\\mathbf{M}\\times\\mathbf{B}_{\\mathrm{eff}})],\\;\\,' ...
     '\\alpha = %.2f,\\;\\,\\gamma = %.3f\\,\\mathrm{rad/(ps\\cdot T)},\\;\\,' ...
     '\\frac{2A_{\\mathrm{ex}}}{M_s} = %s\\,\\mathrm{T}\\cdot\\mathrm{mm}^2$'], ...
    cfg.alpha, cfg.gamma, sci_tex(cfg.c_ex));

str_line3 = sprintf( ...
    ['$\\mathrm{LG\\;Beam\\;1\\;(Red):}\\;\\,f_{1} = %.2f\\,\\mathrm{THz},\\;\\,p_{1} = %d,\\;\\,l_{1} = %d,\\;\\,s_{1} = %d,\\;\\,' ...
     'E_{0} = %.1f\\,\\mathrm{GV/m},\\;\\,w_{0} = %.1f\\,\\mathrm{mm},\\;\\,' ...
     't_{c1} = %.1f\\,\\mathrm{ps},\\;\\,\\tau_{1} = %.1f\\,\\mathrm{ps}$'], ...
    opt1.freq, opt1.p, opt1.l, opt1.s, opt1.E0, opt1.w0, ...
    cfg.t_Gauss_center_1, cfg.t_Gauss_width_1);

str_line4 = sprintf( ...
    ['$\\mathrm{LG\\;Beam\\;2\\;(Blue):}\\;\\,f_{2} = %.2f\\,\\mathrm{THz},\\;\\,p_{2} = %d,\\;\\,l_{2} = %d,\\;\\,s_{2} = %d,\\;\\,' ...
     'E_{0} = %.1f\\,\\mathrm{GV/m},\\;\\,w_{0} = %.1f\\,\\mathrm{mm},\\;\\,' ...
     't_{c2} = %.1f\\,\\mathrm{ps},\\;\\,\\tau_{2} = %.1f\\,\\mathrm{ps}\\;\\,' ...
     '(\\mathrm{Gap} = 0.1\\tau_{1})$'], ...
    opt2.freq, opt2.p, opt2.l, opt2.s, opt2.E0, opt2.w0, ...
    cfg.t_Gauss_center_2, cfg.t_Gauss_width_2);

% Optional alternative text:
%
% str_line4 = sprintf(['Superposed with $\\mathrm{LG\\;Beam\\;2\\;(Blue):}\\;\\,f_{2} = %.2f\\,\\mathrm{THz},\\;\\,p_{2} = %d,\\;\\,l_{2} = %d,\\;\\,s_{2} = %d,\\;\\,' ...
%     'E_{0} = %.1f\\,\\mathrm{GV/m},\\;\\,w_{0} = %.1f\\,\\mathrm{mm},\\;\\,' ...
%     't_{c2} = %.1f\\,\\mathrm{ps},\\;\\,\\tau_{2} = %.1f\\,\\mathrm{ps}\\;\\,$'], ...
%     opt2.freq, opt2.p, opt2.l, opt2.s, opt2.E0, opt2.w0, ...
%     cfg.t_Gauss_center_2, cfg.t_Gauss_width_2);
%
% str_line4 = sprintf(['No erasing Beam 2']);

text(ax_param_board, x_txt, y_vec(1), str_line1, ...
    'FontSize', param_fontsize, ...
    'Interpreter', TXT_INTERP, ...
    'VerticalAlignment', 'middle', ...
    'Color', [0.15 0.15 0.20]);

text(ax_param_board, x_txt, y_vec(2), str_line2, ...
    'FontSize', param_fontsize, ...
    'Interpreter', TXT_INTERP, ...
    'VerticalAlignment', 'middle', ...
    'Color', [0.15 0.15 0.20]);

text(ax_param_board, x_txt, y_vec(3), str_line3, ...
    'FontSize', param_fontsize, ...
    'Interpreter', TXT_INTERP, ...
    'VerticalAlignment', 'middle', ...
    'Color', color_beam1);

text(ax_param_board, x_txt, y_vec(4), str_line4, ...
    'FontSize', param_fontsize, ...
    'Interpreter', TXT_INTERP, ...
    'VerticalAlignment', 'middle', ...
    'Color', color_beam2);


%% 20. Arrow geometry and halo surfaces
% Only every plot_stride-th grid point is displayed as a 3D arrow.
% This changes the displayed arrow density, not the simulation mesh.
%
% Each arrow consists of a cylindrical shaft and a conical head.
% A translucent disk beneath each arrow produces the halo effect.

stride = cfg.plot_stride;

[i_grid, j_grid] = meshgrid(1:stride:Nx, 1:stride:Ny);

i_idx_list = i_grid(:);
j_idx_list = j_grid(:);

num_arrows = length(i_idx_list);

[cyl_X, cyl_Y, cyl_Z, cone_X, cone_Y, cone_Z] = ...
    local_generate_bold_arrow();

base_arrow_scale = dx * stride * 0.82;

cyl_X_u = cyl_X * base_arrow_scale;
cyl_Y_u = cyl_Y * base_arrow_scale;
cyl_Z_u = cyl_Z * base_arrow_scale;

cone_X_u = cone_X * base_arrow_scale;
cone_Y_u = cone_Y * base_arrow_scale;
cone_Z_u = cone_Z * base_arrow_scale;

n_disk = 16;

[disk_r, disk_theta] = meshgrid( ...
    linspace(0, 1.8 * base_arrow_scale, n_disk), ...
    linspace(0, 2*pi, n_disk));

disk_X = disk_r .* cos(disk_theta);
disk_Y = disk_r .* sin(disk_theta);
disk_Z = zeros(size(disk_X));

disk_alpha = exp(- (disk_r / (base_arrow_scale * 0.85)).^2);

max_r_range = max(abs(cfg.x_range));

arrow_transforms = gobjects(num_arrows, 1);
arrow_surfs = gobjects(num_arrows, 2);
halo_surfs = gobjects(num_arrows, 1);

for idx = 1:num_arrows

    arrow_transforms(idx) = hgtransform('Parent', ax_M);

    i = i_idx_list(idx);
    j = j_idx_list(idx);

    halo_surfs(idx) = surface( ...
        disk_X + xv(i,j), ...
        disk_Y + yv(i,j), ...
        disk_Z - 0.02, ...
        ones(size(disk_X)), ...
        'AlphaData', disk_alpha, ...
        'FaceAlpha', 'interp', ...
        'Parent', ax_M, ...
        'EdgeColor', 'none', ...
        'FaceLighting', 'none');

    h_cyl = surface( ...
        cyl_X_u, cyl_Y_u, cyl_Z_u, ...
        'Parent', arrow_transforms(idx), ...
        'EdgeColor', 'none', ...
        'FaceLighting', 'phong');

    h_cone = surface( ...
        cone_X_u, cone_Y_u, cone_Z_u, ...
        'Parent', arrow_transforms(idx), ...
        'EdgeColor', 'none', ...
        'FaceLighting', 'phong');

    arrow_surfs(idx, :) = [h_cyl, h_cone];
end


%% 21. Animation playback and video recording
% Update the diagnostic panels and arrow scene from the stored snapshots.
% No magnetic time integration takes place in this loop.

z_axis = [0; 0; 1];
cam_pos = campos(ax_M);

fprintf('---> Starting Animation Playback and Video Frame Capture...\n');

for k = 1:save_idx

    cur_t = t_history(k);
    cur_Q = Q_history(k);

    % Update spatial maps.
    set(h_skDens, 'CData', saved_skDens(:,:,k)');

    set(h_By, 'CData', saved_By(:,:,k)');
    set(h_Bz, 'CData', saved_Bz(:,:,k)');

    set(h_proj2D, 'CData', saved_M(:,:,3,k)');

    % Reveal each history up to the current frame.
    set(h_plot_I1, ...
        'XData', t_history(1:k), ...
        'YData', I1_history(1:k));

    set(h_plot_I2, ...
        'XData', t_history(1:k), ...
        'YData', I2_history(1:k));

    set(h_plot_Q, ...
        'XData', t_history(1:k), ...
        'YData', Q_history(1:k));

    set(h_plot_QR, 'YData', saved_Qrad(:, k));

    Mx = double(saved_M(:,:,1,k));
    My = double(saved_M(:,:,2,k));
    Mz = double(saved_M(:,:,3,k));

    % The normalized spatial gradient controls visual emphasis only.
    dMz_dx = zeros(Nx, Ny);
    dMz_dy = zeros(Nx, Ny);

    dMz_dx(2:Nx-1, :) = ...
        (Mz(3:Nx, :) - Mz(1:Nx-2, :)) / (2 * dx);

    dMz_dy(:, 2:Ny-1) = ...
        (Mz(:, 3:Ny) - Mz(:, 1:Ny-2)) / (2 * dy);

    grad_mag = sqrt(dMz_dx.^2 + dMz_dy.^2);
    max_g = max(grad_mag(:));

    if max_g < 1e-5
        max_g = 1e-5;
    end

    grad_norm = grad_mag / max_g;

    for idx = 1:num_arrows

        i = i_idx_list(idx);
        j = j_idx_list(idx);

        px = xv(i,j);
        py = yv(i,j);
        pz = 0.0;

        v = [Mx(i,j); My(i,j); Mz(i,j)];
        v_norm = norm(v);

        if v_norm < 1e-6
            v = [0; 0; 1];
        else
            v = v / v_norm;
        end

        % Rotate each arrow from +z onto the local magnetization direction.
        rot_axis = cross(z_axis, v);

        sin_a = norm(rot_axis);
        cos_a = dot(z_axis, v);

        if sin_a < 1e-6

            if cos_a > 0
                R = eye(3);
            else
                R = [-1 0 0; 0 1 0; 0 0 -1];
            end

        else

            u = rot_axis / sin_a;

            Ux = [ ...
                0 -u(3) u(2); ...
                u(3) 0 -u(1); ...
                -u(2) u(1) 0];

            R = cos_a * eye(3) ...
                + sin_a * Ux ...
                + (1 - cos_a) * (u * u');
        end

        g_val = grad_norm(i, j);
        scale_factor = 0.95 + 0.10 * g_val;

        T = makehgtform('translate', [px, py, pz]) * ...
            [R, [0;0;0]; 0,0,0,1] * ...
            makehgtform('scale', scale_factor);

        set(arrow_transforms(idx), 'Matrix', T);

        dist_to_cam = norm([px, py, pz] - cam_pos);

        norm_dist = max( ...
            0.0, min(1.0, (dist_to_cam - 12.0) / 10.0));

        depth_alpha = max(0.60, 1.0 - 0.15 * norm_dist);

        r_dist = sqrt(px^2 + py^2);

        edge_fade = exp( ...
            -0.5 * (r_dist / (max_r_range * 0.90))^2);

        spatial_weight = max(0.28, edge_fade);

        fade_compensation = 1.0 + 1.8 * g_val;

        final_alpha = min( ...
            1.0, depth_alpha * spatial_weight * fade_compensation);

        color_val = (Mz(i,j) + 1) / 2;

        base_color = local_get_colormap_color( ...
            custom_cmap, color_val);

        set(arrow_surfs(idx, 1), ...
            'FaceColor', base_color, ...
            'FaceAlpha', final_alpha);

        set(arrow_surfs(idx, 2), ...
            'FaceColor', base_color, ...
            'FaceAlpha', final_alpha);

        % Update the colored halo beneath the arrow.
        abs_Mz = abs(Mz(i,j));

        halo_face_alpha = ...
            depth_alpha * 0.45 * (0.4 + 0.6 * abs_Mz);

        set(halo_surfs(idx), ...
            'FaceColor', base_color, ...
            'FaceAlpha', 'interp', ...
            'AlphaData', disk_alpha * halo_face_alpha);
    end

    set(status_txt, 'String', sprintf( ...
        '$t = %.2f\\,\\mathrm{ps}\\;\\;|\\;\\;Q = %.3f$', ...
        cur_t, cur_Q));

    drawnow limitrate;

    frame = getframe(fig_main);
    writeVideo(v_writer, frame);
end

close(v_writer);

fprintf( ...
    '---> Animation Playback Finished and Video Saved: %s\n', ...
    video_filename);


%% ========================================================================
% Local helper functions
% =========================================================================

function [cX, cY, cZ, kX, kY, kZ] = local_generate_bold_arrow()
%LOCAL_GENERATE_BOLD_ARROW Construct a shaft and head along the +z axis.
% The returned surfaces are subsequently scaled, rotated, and translated.

    n_pts = 24;

    r_cyl = 0.075;

    [cX, cY, cZ] = cylinder(r_cyl, n_pts);
    cZ = cZ * 0.70;

    r_cone = 0.18;

    [kX, kY, kZ] = cylinder([r_cone, 0], n_pts);
    kZ = kZ * 0.30 + 0.70;
end


function cmap = local_create_art_colormap()
%LOCAL_CREATE_ART_COLORMAP Build the blue-to-red color map.
% The same map is used for the magnetic images and 3D arrows.

    N = 256;
    pos = [0.0, 0.33, 0.66, 1.0];

    colors = [
        0.15 0.40 0.90;
        0.40 0.75 0.95;
        1.00 0.92 0.60;
        0.95 0.30 0.30
    ];

    r = interp1(pos, colors(:,1), linspace(0,1,N), 'pchip');
    g = interp1(pos, colors(:,2), linspace(0,1,N), 'pchip');
    b = interp1(pos, colors(:,3), linspace(0,1,N), 'pchip');

    cmap = [r', g', b'];
end


function color = local_get_colormap_color(cmap, val)
%LOCAL_GET_COLORMAP_COLOR Map a value between zero and one to an RGB color.

    val = max(0, min(1, val));

    idx = round(val * (size(cmap, 1) - 1)) + 1;

    color = cmap(idx, :);
end


function s = local_num_to_sci_tex(x)
%LOCAL_NUM_TO_SCI_TEX Format a number for the LaTeX parameter panel.

    if x == 0
        s = '0';
        return;
    end

    e = floor(log10(abs(x)));
    m = x / 10^e;

    s = sprintf('%.2f\\times10^{%d}', m, e);
end


function env = local_time_envelope(t, cfg, options)
%LOCAL_TIME_ENVELOPE Evaluate the temporal amplitude envelope.
% The Gaussian convention is exp[-(t-t_center)^2/t_width^2].
% If Gaussian pulses are disabled, the envelope is constant.

    if options.GaussPulseSet

        t_delayed = t - (0.0 - cfg.z0)/options.c;

        env = exp( ...
            -(t_delayed - options.t_Gauss_center) .^ 2 ...
            / (options.t_Gauss_width ^ 2));

    else

        env = 1.0;

    end
end


function cfg = local_get_quick_config()
%LOCAL_GET_QUICK_CONFIG Define simulation and optical parameters.
%
% Numerical settings:
%   x_range, y_range  Spatial domain in mm.
%   grid_num          Number of points along each spatial direction.
%   plot_stride       Spacing between displayed arrows, in grid points.
%   t_start, t_max    Integration interval in ps.
%   dt                Integration time step in ps.
%   save_interval     Number of integration steps between stored snapshots.
%
% Beam settings:
%   freq              Optical frequency in THz.
%   E0                Electric-field scale in GV/m.
%   w0                Beam waist in mm.
%   p, l              LG radial and azimuthal indices.
%   s                 Circular-polarization sign.
%   phi0_t            Initial temporal phase in radians.
%   phi0_xy           Relative x/y amplitude angle in radians.
%   t_Gauss_center    Gaussian envelope center in ps.
%   t_Gauss_width     Gaussian envelope width parameter in ps.

    % Spatial domain and grid.
    cfg.x_range = [-3, 3];
    cfg.y_range = [-3, 3];

    cfg.grid_num = 200;
    cfg.plot_stride = 10;

    % Integration and snapshot storage.
    cfg.t_start = 0.0;
    cfg.t_max = 600.0;

    cfg.dt = 0.01;
    cfg.save_interval = 13;

    % Gilbert damping and positive gyromagnetic-ratio magnitude.
    cfg.alpha = 0.25;
    cfg.gamma = 0.176;                 % rad/(ps T)

    % Magnetic material parameters.
    A_ex = 2.1e-11;                    % J/m
    Ms = 1.7e6;                       % A/m

    % Convert the exchange-field coefficient from T m^2 to T mm^2.
    cfg.c_ex = 2*A_ex/Ms*10^6;

    % Optional uniaxial anisotropy.
    cfg.c_ani = 0.0;
    cfg.uhat = [0, 0, 1];

    % Static external magnetic field.
    cfg.B_ext_magnitude = 0.0;
    cfg.B_ext_direction = [0, 0, 1];

    % Beam-axis coordinates and focal-plane offset.
    cfg.xc = 0.0;
    cfg.yc = 0.0;
    cfg.z0 = 0.0;

    cfg.c = 0.3;                       % mm/ps
    cfg.time_evolute = true;

    % Beam 1.
    cfg.freq_1 = 0.5;
    cfg.E0_1 = 5;
    cfg.w0_1 = 1;
    cfg.n_1 = 1.0;

    cfg.phi0_t_1 = 0.0;
    cfg.phi0_xy_1 = pi/4;

    cfg.p_1 = 0;
    cfg.l_1 = 0;
    cfg.s_1 = 1;

    cfg.t_Gauss_center_1 = 80.0;
    cfg.t_Gauss_width_1 = 35.0;

    % Beam 2.
    cfg.freq_2 = 0.5;
    cfg.E0_2 = 5;
    cfg.w0_2 = 1;
    cfg.n_2 = 1.0;

    cfg.phi0_t_2 = 0.0;
    cfg.phi0_xy_2 = pi/4;

    cfg.p_2 = 0;
    cfg.l_2 = 0;
    cfg.s_2 = -1;

    cfg.t_Gauss_width_2 = 35.0;

    % Set the pulse separation using intervals extending three Gaussian widths
    % on either side of each pulse center. Gaussian tails are not truncated.
    t_end_1 = cfg.t_Gauss_center_1 + 3 * cfg.t_Gauss_width_1;

    gap = 0.1 * cfg.t_Gauss_width_1;

    cfg.t_Gauss_center_2 = ...
        t_end_1 + gap + 3 * cfg.t_Gauss_width_2;
end


function [u_spatial, w_angular] = local_precompute_LG_spatial( ...
        x, y, z, cfg, options)
%LOCAL_PRECOMPUTE_LG_SPATIAL Evaluate the fixed complex LG field amplitude.
%
% The returned amplitude is E0 times a dimensionless LG spatial mode.
% No additional factor of 1/w0 is included.

    X = (x - cfg.xc);
    Y = (y - cfg.yc);
    Z = (z - cfg.z0);

    freq = options.freq;
    E0 = options.E0;
    w0 = options.w0;
    n = options.n;

    p = options.p;
    l = options.l;
    c = options.c;

    w_angular = 2 * pi * freq;
    k = w_angular / c;

    zR = (n * k * w0 ^ 2 / 2);

    wz = w0 * sqrt(1 + (Z / zR) .^ 2);

    r = sqrt(X .^ 2 + Y .^ 2);
    phi = angle(X + 1j * Y);

    phiGouy = (2 * p + abs(l) + 1) * atan(Z / zR);

    Lpl = laguerreL(p, abs(l), 2 * r .^ 2 ./ wz .^ 2);

    Cpl = sqrt(2 * factorial(p) / pi / factorial(p + abs(l)));

    u_spatial = ...
        E0 * Cpl * (sqrt(2) * r ./ wz) .^ (abs(l)) ...
        .* Lpl .* (w0 ./ wz) .* ...
        exp(-1j * phiGouy ...
        + 1j * (l * phi + k * Z ...
        + k * r .^ 2 ./ (2 * (Z - 1j * zR))));
end


function [Bx, By, Bz] = local_compute_laser_B_fields_fast( ...
        xv, yv, t, cfg, options, u_spatial, w_angular)
%LOCAL_COMPUTE_LASER_B_FIELDS_FAST Evaluate one beam's real magnetic field.
%
% The transverse components use By = Ex/c and Bx = -Ey/c.
% The longitudinal component uses the transverse curl of the complex
% vector potential, with A = -i E/omega.

    phi_t = options.phi0_t;

    if options.time_evolute
        phi_t = phi_t + w_angular * t;
    end

    if options.GaussPulseSet

        t_delayed = t - (0.0 - cfg.z0)/options.c;

        t_envelop = exp( ...
            -(t_delayed - options.t_Gauss_center) .^ 2 ...
            / (options.t_Gauss_width ^ 2));

    else

        t_envelop = 1.0;

    end

    pol_m_x = cos(options.phi0_xy);
    pol_m_y = sin(options.phi0_xy);

    phase_factor = exp(-1j * phi_t) * t_envelop;

    Ex = u_spatial .* (phase_factor * pol_m_x);

    Ey = u_spatial .* ...
        (phase_factor * exp(-1j * options.s * pi / 2) * pol_m_y);

    By = real(Ex / options.c);
    Bx = real(-Ey / options.c);

    Ax = -1j / w_angular * Ex;
    Ay = -1j / w_angular * Ey;

    [Nx, Ny] = size(Ax);

    Bz = zeros(Nx, Ny);

    dx = xv(2,1) - xv(1,1);
    dy = yv(1,2) - yv(1,1);

    % Centered differences in the interior.
    dAy_dx = ...
        (Ay(3:Nx, 2:Ny-1) - Ay(1:Nx-2, 2:Ny-1)) / (2 * dx);

    dAx_dy = ...
        (Ax(2:Nx-1, 3:Ny) - Ax(2:Nx-1, 1:Ny-2)) / (2 * dy);

    Bz(2:Nx-1, 2:Ny-1) = dAy_dx - dAx_dy;

    % One-sided differences at the two x boundaries.
    Bz(1, 2:Ny-1) = ...
        (Ay(2, 2:Ny-1) - Ay(1, 2:Ny-1))/dx ...
        - (Ax(1, 3:Ny) - Ax(1, 1:Ny-2))/(2*dy);

    Bz(Nx, 2:Ny-1) = ...
        (Ay(Nx, 2:Ny-1) - Ay(Nx-1, 2:Ny-1))/dx ...
        - (Ax(Nx, 3:Ny) - Ax(Nx, 1:Ny-2))/(2*dy);

    % The outer y columns retain their initialized values.
    Bz = real(Bz);
end


function [Ex, Ey, Ez] = local_E_LG_at_center_fast( ...
        t, cfg, options, w_angular)
%LOCAL_E_LG_AT_CENTER_FAST Evaluate the on-axis electric field.
% This helper is retained even though the main script does not call it.

    phi_t = options.phi0_t;

    if options.time_evolute
        phi_t = phi_t + w_angular * t;
    end

    t_delayed = t - (0.0 - cfg.z0)/options.c;

    if options.GaussPulseSet

        t_envelop = exp( ...
            -(t_delayed - options.t_Gauss_center) .^ 2 ...
            / (options.t_Gauss_width ^ 2));

    else

        t_envelop = 1.0;

    end

    p = options.p;
    l = options.l;
    E0 = options.E0;

    if l == 0

        Cpl = sqrt(2 * factorial(p) / pi / factorial(p));
        u_center = E0 * Cpl;

    else

        u_center = 0;

    end

    pol_m_x = cos(options.phi0_xy);
    pol_m_y = sin(options.phi0_xy);

    Ex = u_center * exp(-1j * phi_t) * pol_m_x * t_envelop;

    Ey = u_center ...
        * exp(-1j * (phi_t + options.s * pi / 2)) ...
        * pol_m_y * t_envelop;

    Ez = 0;
end


function M_next = local_llg_step_fast(M, B_total, alpha, dt, gamma)
%LOCAL_LLG_STEP_FAST Advance the explicit LLG equation by one Euler step.
% Normalize each local magnetization after the update.

    cross_mb = cross(M, B_total, 3);
    cross_m_crossmb = cross(M, cross_mb, 3);

    denom = 1 + alpha^2;

    M_next = M + dt * ( ...
        -gamma/denom * cross_mb ...
        -gamma*alpha/denom * cross_m_crossmb);

    norm_m = sqrt(sum(M_next.^2, 3));

    norm_m(norm_m < 1e-12) = 1.0;

    M_next = M_next ./ norm_m;
end


function B_eff = local_build_B_eff_fast( ...
        M, c_ex, dx, B_ext, c_ani, uhat)
%LOCAL_BUILD_B_EFF_FAST Add exchange, anisotropy, and applied fields.
% B_ext includes the optical fields and any static external field.

    B_ex = zeros(size(M));

    B_ex(:,:,1) = c_ex * local_laplacian_fast(M(:,:,1), dx);
    B_ex(:,:,2) = c_ex * local_laplacian_fast(M(:,:,2), dx);
    B_ex(:,:,3) = c_ex * local_laplacian_fast(M(:,:,3), dx);

    u_tensor = reshape(uhat, 1, 1, 3);

    B_ani = c_ani * sum(M .* u_tensor, 3) .* u_tensor;

    B_eff = B_ex + B_ani + B_ext;
end


function lap = local_laplacian_fast(f, dx)
%LOCAL_LAPLACIAN_FAST Evaluate the five-point Laplacian.
% Reflected ghost values implement homogeneous Neumann boundaries.
% The same spacing dx is used along both spatial directions.

    [Nx, Ny] = size(f);

    lap = zeros(Nx, Ny);

    % Interior grid points.
    lap(2:Nx-1, 2:Ny-1) = ...
        f(3:Nx, 2:Ny-1) ...
        + f(1:Nx-2, 2:Ny-1) ...
        + f(2:Nx-1, 3:Ny) ...
        + f(2:Nx-1, 1:Ny-2) ...
        - 4 * f(2:Nx-1, 2:Ny-1);

    % Left and right boundaries.
    lap(1, 2:Ny-1) = ...
        2*f(2, 2:Ny-1) ...
        + f(1, 3:Ny) ...
        + f(1, 1:Ny-2) ...
        - 4 * f(1, 2:Ny-1);

    lap(Nx, 2:Ny-1) = ...
        2*f(Nx-1, 2:Ny-1) ...
        + f(Nx, 3:Ny) ...
        + f(Nx, 1:Ny-2) ...
        - 4 * f(Nx, 2:Ny-1);

    % Bottom and top boundaries.
    lap(2:Nx-1, 1) = ...
        2*f(2:Nx-1, 2) ...
        + f(3:Nx, 1) ...
        + f(1:Nx-2, 1) ...
        - 4 * f(2:Nx-1, 1);

    lap(2:Nx-1, Ny) = ...
        2*f(2:Nx-1, Ny-1) ...
        + f(3:Nx, Ny) ...
        + f(1:Nx-2, Ny) ...
        - 4 * f(2:Nx-1, Ny);

    % Corner grid points.
    lap(1, 1) = ...
        2*f(2, 1) + 2*f(1, 2) - 4*f(1, 1);

    lap(Nx, 1) = ...
        2*f(Nx-1, 1)+ 2*f(Nx, 2) - 4*f(Nx, 1);

    lap(1, Ny) = ...
        2*f(2, Ny) + 2*f(1, Ny-1) - 4*f(1, Ny);

    lap(Nx, Ny) = ...
        2*f(Nx-1, Ny)+ 2*f(Nx, Ny-1) - 4*f(Nx, Ny);

    lap = lap / (dx * dx);
end


function Q = local_skyrmion_number_fast(M)
%LOCAL_SKYRMION_NUMBER_FAST Return only the total topological charge.
    [~, Q] = local_skyrmion_density_and_Q(M);
end


function [omega, Q] = local_skyrmion_density_and_Q(M)
%LOCAL_SKYRMION_DENSITY_AND_Q Calculate signed cell charges and total Q.
%
% Each square cell is divided into the two ordered triangles:
%   (00, 10, 11)
%   (00, 11, 01)
%
% The signed solid angle of each triangle is evaluated with atan2.
% Dividing the sum by 4*pi gives the integrated cell charge.
% Consequently, summing omega requires no additional factor of dx*dy.

    m00 = M(1:end-1, 1:end-1, :);
    m10 = M(2:end, 1:end-1, :);

    m11 = M(2:end, 2:end, :);
    m01 = M(1:end-1, 2:end, :);

    % First triangle.
    cross1 = cross(m10, m11, 3);
    num1 = sum(m00 .* cross1, 3);

    den1 = 1 ...
        + sum(m00.*m10, 3) ...
        + sum(m10.*m11, 3) ...
        + sum(m11.*m00, 3);

    omega1 = 2 * atan2(num1, den1);

    % Second triangle.
    cross2 = cross(m11, m01, 3);
    num2 = sum(m00 .* cross2, 3);

    den2 = 1 ...
        + sum(m00.*m11, 3) ...
        + sum(m11.*m01, 3) ...
        + sum(m01.*m00, 3);

    omega2 = 2 * atan2(num2, den2);

    omega = (omega1 + omega2) / (4 * pi);

    Q = sum(omega(:));
end