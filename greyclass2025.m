%% AMIR HASHEMI SHIRAZ UNIVERSITY OF TECHNOLOGYclear; close all; clc;

%% 1. Load and preprocess real image
fprintf('Loading and preparing image...\n');

% === Choose your own image file ===
[filename, pathname] = uigetfile('D:\[01] sutech\images\sar.jpg');
if isequal(filename, 0)
    error('No image selected.');
end

img = imread(fullfile(pathname, filename));

% Convert to grayscale (only if needed)
if ndims(img) == 3
    img_gray = im2double(rgb2gray(img));
else
    img_gray = im2double(img);
end

[M, N] = size(img_gray);

%% 2. Add Gaussian noise
fprintf('Adding Gaussian noise...\n');
sigma = 0; % Adjust for noise level (0.1 = moderate)
noisy_image = img_gray + sigma * randn(M, N);
noisy_image = min(max(noisy_image, 0), 1); % clip to [0,1]

%% 3. Define classification parameters
fprintf('Setting up classifier...\n');
num_classes = 4;
mu = linspace(0, 1, num_classes); % class means
classified_3x3 = classify_window(noisy_image, mu, 3);
classified_5x5 = classify_window(noisy_image, mu, 5);

%% 4. Quantization Error Display
fprintf('\n=== CLASSIFICATION SUMMARY ===\n');
original_quantized = interp1(mu, mu, discretize(img_gray, [0 mu(2:end) 1]));
error_3x3 = mean((classified_3x3(:) - original_quantized(:)).^2);
error_5x5 = mean((classified_5x5(:) - original_quantized(:)).^2);
fprintf('3x3 MSE: %.4f\n', error_3x3);
fprintf('5x5 MSE: %.4f\n', error_5x5);

%% 5. Display everything in subplots
fprintf('Displaying all results in subplots...\n');
figure('Position', [200, 200, 900, 700]);

subplot(2,2,1);
imshow(img_gray, []);
title('Original Grayscale Image');
axis image;

subplot(2,2,2);
imshow(noisy_image, []);
title(['Noisy Image (\sigma = ' num2str(sigma) ')']);
axis image;

subplot(2,2,3);
imshow(classified_3x3, []);
title(['3×3 Classification (MSE=' num2str(error_3x3, '%.4f') ')']);
axis image;

subplot(2,2,4);
imshow(classified_5x5, []);
title(['5×5 Classification (MSE=' num2str(error_5x5, '%.4f') ')']);
axis image;

sgtitle('Image Classification Simulation (Noise & Windowed Smoothing)', 'FontWeight', 'bold');

fprintf('\nSimulation complete. Results displayed in subplots.\n');

%% ==========================================================
% === Local Function (must be at end of file) ===============
% ==========================================================

function classified = classify_window(noisy_image, mu, window_size)
    [M, N] = size(noisy_image);
    border = floor(window_size / 2);
    padded = padarray(noisy_image, [border border], 'replicate');
    classified = zeros(M, N);
    num_classes = length(mu);

    for i = 1:M
        for j = 1:N
            window = padded(i:i+2*border, j:j+2*border);
            min_distance = inf;
            best_class_value = mu(1);
            for k = 1:num_classes
                mean_matrix = mu(k) * ones(window_size);
                distance = sum(sum((window - mean_matrix).^2));
                if distance < min_distance
                    min_distance = distance;
                    best_class_value = mu(k);
                end
            end
            classified(i,j) = best_class_value;
        end
    end
end


