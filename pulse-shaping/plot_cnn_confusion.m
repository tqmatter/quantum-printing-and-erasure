% plot_cnn_confusion.m
% Draw the classification-count figure from cnn_test_results.
% Run prepare_cnn_test_results first. Counts and within-class percentages are
% displayed with a shared tile style; the script does not retrain the model.

%% Classification outcomes
% The input structure is prepared by prepare_cnn_test_results.m using the
% held-out predictions of the supplied classifier.

%% Read the evaluated test results

if ~exist('cnn_test_results', 'var')
    error('Run the CNN analysis script first to create cnn_test_results.');
end

% Rows are true LLG outcomes, columns are CNN predictions; both are ordered
% [success, failure]. Diagonal entries count correct predictions.
counts = double(cnn_test_results.count_matrix);
row_totals = sum(counts, 2);

if any(row_totals == 0)
    error('Both true classes must contain at least one sample.');
end

% Normalize each row by its true-class count. Thus the first diagonal
% percentage is success recall, and the second is failure recall.
percentages = 100 * counts ./ row_totals;

% Use the classification threshold and test-set size from the same evaluated data.
threshold = cnn_test_results.threshold;
N_test = sum(counts(:));

%% Shared style

% Use a common font and two colors to distinguish correct and incorrect
% outcomes. The remaining parameters affect only the displayed geometry.
font_name = 'Times New Roman';
font_size = 17;

color_correct = [0.12, 0.34, 0.56];
color_error = [0.98, 0.90, 0.83];

color_correct_text = [1.00, 1.00, 1.00];
color_error_text = [0.55, 0.26, 0.13];
color_text = [0.17, 0.20, 0.24];

% Leave a uniform gap between neighboring matrix cells.
gap = 0.080;
tile_size = 1 - gap;

%% Figure layout

% Create a single axes with space for row headings, column headings, and
% the test information. Hide numerical axes because the tiles are categorical.
fig_confusion = figure( ...
    'Color', 'w', ...
    'Units', 'centimeters', ...
    'Position', [3, 3, 18, 18], ...
    'Renderer', 'painters', ...
    'Name', 'CNN classification outcomes', ...
    'NumberTitle', 'off');

ax = axes(fig_confusion, ...
    'Position', [0.025, 0.025, 0.95, 0.95]);

hold(ax, 'on');

xlim(ax, [-0.90, 2.14]);
ylim(ax, [-0.48, 2.72]);

daspect(ax, [1, 1, 1]);
axis(ax, 'off');

%% Draw tiles with matching depth and highlights

% Draw one identical tile for each combination of true and predicted class.
% Choose its color according to whether the prediction is correct.
for row = 1:2
    for col = 1:2

        x0 = col - 1 + gap/2;
        y0 = 2 - row + gap/2;

        if row == col
            fill_color = color_correct;
            text_color = color_correct_text;
        else
            fill_color = color_error;
            text_color = color_error_text;
        end

        draw_raised_tile(ax, x0, y0, tile_size, fill_color);

        % At the center of the tile, display the sample count and the corresponding
        % percentage of the true class.
        xc = col - 0.5;
        yc = 2.5 - row;

        h = add_label(ax, xc, yc + 0.12, ...
            sprintf('%d', counts(row, col)), ...
            font_name, font_size, text_color);
        set(h, 'FontWeight', 'bold');

        add_label(ax, xc, yc - 0.14, ...
            sprintf('%.2f%%', percentages(row, col)), ...
            font_name, font_size, text_color);
    end
end

%% Predicted-class labels

% Label the two prediction columns with their corresponding classes.
h = add_label(ax, 1.0, 2.48, 'CNN prediction', ...
    font_name, font_size, color_text);
set(h, 'FontWeight', 'bold');

add_label(ax, 0.5, 2.17, 'Success', ...
    font_name, font_size, color_text);

add_label(ax, 1.5, 2.17, 'Failure', ...
    font_name, font_size, color_text);

% Label the two true-outcome rows so the matrix orientation is explicit.
%% True-class labels

h = add_label(ax, -0.13, 1.5, 'Success', ...
    font_name, font_size, color_text);
set(h, 'HorizontalAlignment', 'right');

h = add_label(ax, -0.13, 0.5, 'Failure', ...
    font_name, font_size, color_text);
set(h, 'HorizontalAlignment', 'right');

h = add_label(ax, -0.74, 1.0, 'LLG outcome', ...
    font_name, font_size, color_text);
set(h, 'Rotation', 90, 'FontWeight', 'bold');

%% Test information

% Display the panel marker, test-set size, and classification threshold.
h = add_label(ax, -0.78, 2.48, '(a)', ...
    font_name, font_size, color_text);
set(h, 'HorizontalAlignment', 'left');

add_label(ax, 1.0, -0.25, ...
    sprintf('p = %.1f    |    N = %d', threshold, N_test), ...
    font_name, font_size, color_text);

drawnow;

%% Optional export

%% Local functions

function draw_raised_tile(ax, x0, y0, w, fill_color)
% Draw the same shadow, bevel, and highlight geometry for each confusion-matrix tile.

    %% Soft shadow
    % Define the offset and opacity-like color gradient for the soft shadow.
    offset_x = 0.018;
    offset_y = -0.022;
    max_spread = 0.016;
    n_layers = 16;

    % Stack slightly expanded rectangles to obtain a smooth shadow effect.
    for k = 1:n_layers
        fraction = k/n_layers;
        spread = max_spread*(1 - fraction);
        gray = 0.995 - 0.105*fraction^1.5;

        rectangle(ax, ...
            'Position', [ ...
                x0 + offset_x - spread, ...
                y0 + offset_y - spread, ...
                w + 2*spread, ...
                w + 2*spread], ...
            'FaceColor', gray*[1, 1, 1], ...
            'EdgeColor', 'none');
    end

    %% Tile bevel
    % Draw the colored tile and bevels along its four edges. All four tiles use
    % identical bevel widths and highlight colors.

    b = 0.023*w;

    top_color = [0.98, 0.98, 0.98];
    left_color = [0.92, 0.93, 0.94];
    right_color = [0.70, 0.72, 0.74];
    bottom_color = [0.63, 0.65, 0.68];

    patch(ax, ...
        [x0, x0+w, x0+w-b, x0+b], ...
        [y0+w, y0+w, y0+w-b, y0+w-b], ...
        top_color, ...
        'EdgeColor', 'none');

    patch(ax, ...
        [x0, x0+b, x0+b, x0], ...
        [y0, y0+b, y0+w-b, y0+w], ...
        left_color, ...
        'EdgeColor', 'none');

    patch(ax, ...
        [x0+w, x0+w, x0+w-b, x0+w-b], ...
        [y0, y0+w, y0+w-b, y0+b], ...
        right_color, ...
        'EdgeColor', 'none');

    patch(ax, ...
        [x0, x0+b, x0+w-b, x0+w], ...
        [y0, y0+b, y0+b, y0], ...
        bottom_color, ...
        'EdgeColor', 'none');

    %% Colored central face
    % Fill the central face with the class-specific color, leaving the
    % same bevel thickness around every tile.

    rectangle(ax, ...
        'Position', [x0+b, y0+b, w-2*b, w-2*b], ...
        'FaceColor', fill_color, ...
        'EdgeColor', 'none');
end

function h = add_label(ax, x, y, label, font_name, font_size, color)
% Place a text label using the shared figure typography.

    % Place a categorical text label within the matrix axes.
    h = text(ax, x, y, label, ...
        'FontName', font_name, ...
        'FontSize', font_size, ...
        'FontWeight', 'normal', ...
        'Color', color, ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'middle', ...
        'Interpreter', 'none');
end
