%% AMIR HASHEMI SHIRAZ UNIVERSITY OF TECHNOLOGY
clear ; close all; clc;

%% 1. Create the synthetic image 
M =50; N = 50;
% Define gray levels
LEVEL_1 = 1; LEVEL_2 = 2; LEVEL_3 = 3; LEVEL_4 = 4;
% Create four regions
original_image = zeros(M, N);
original_image(1:M/2, 1:N/2)         = LEVEL_1;
original_image(1:M/2, N/2+1:N)       = LEVEL_2;
original_image(M/2+1:M, 1:N/2)       = LEVEL_3;
original_image(M/2+1:M, N/2+1:N)     = LEVEL_4;

%% 2.Adding noise
sigma = 0.5;
noise = sigma * randn(M, N);
noisy_image = original_image + noise;

%% 3. Define classification parameters
mu = [LEVEL_1, LEVEL_2, LEVEL_3, LEVEL_4];
num_classes = length(mu);

classified_3x3 = zeros(M, N);
classified_5x5 = zeros(M, N);

%% 4. 3x3 window classification
window_size_3x3 = 3;
border_3x3 = floor(window_size_3x3 / 2);

for i = 1+border_3x3 : M-border_3x3
    for j = 1+border_3x3 : N-border_3x3
        window = noisy_image(i-border_3x3:i+border_3x3, j-border_3x3:j+border_3x3);
        min_distance = inf;
        best_class_value = 1;
        for k = 1:num_classes
            mean_matrix = mu(k) * ones(window_size_3x3);
            distance = sum(sum((window - mean_matrix).^2));
            if distance < min_distance
                min_distance = distance;
                best_class_value = mu(k);
            end
        end
        classified_3x3(i,j) = best_class_value;
    end
end

% Fill borders
for i = 1:border_3x3
    classified_3x3(i,:) = classified_3x3(border_3x3+1,:);
    classified_3x3(M-border_3x3+i,:) = classified_3x3(M-border_3x3,:);
end
for j = 1:border_3x3
    classified_3x3(:,j) = classified_3x3(:,border_3x3+1);
    classified_3x3(:,N-border_3x3+j) = classified_3x3(:,N-border_3x3);
end

%% 5. 5x5 window classification
window_size_5x5 = 5;
border_5x5 = floor(window_size_5x5 / 2);

for i = 1+border_5x5 : M-border_5x5
    for j = 1+border_5x5 : N-border_5x5
        window = noisy_image(i-border_5x5:i+border_5x5, j-border_5x5:j+border_5x5);
        min_distance = inf;
        best_class_value = 1;
        for k = 1:num_classes
            mean_matrix = mu(k) * ones(window_size_5x5);
            distance = sum(sum((window - mean_matrix).^2));
            if distance < min_distance
                min_distance = distance;
                best_class_value = mu(k);
            end
        end
        classified_5x5(i,j) = best_class_value;
    end
end

% Fill borders
for i = 1:border_5x5
    classified_5x5(i,:) = classified_5x5(border_5x5+1,:);
    classified_5x5(M-border_5x5+i,:) = classified_5x5(M-border_5x5,:);
end
for j = 1:border_5x5
    classified_5x5(:,j) = classified_5x5(:,border_5x5+1);
    classified_5x5(:,N-border_5x5+j) = classified_5x5(:,N-border_5x5);
end

%% 6.results
figure('Position', [200, 200, 1000, 700]);

subplot(2,2,1);
imagesc(original_image);
colormap(gray(5)); colorbar;
clim([1 4]);
title('Synthetic Original Image');
axis image;

subplot(2,2,2);
imagesc(noisy_image);
colormap(gray); colorbar;
title(['Noise Corrupted Image (\sigma = ' num2str(sigma) ')']);
axis image;

subplot(2,2,3);
imagesc(classified_3x3);
colormap(gray(4)); colorbar;
clim([1 4]);
title('Classification using 3×3 Window');
axis image;

subplot(2,2,4);
imagesc(classified_5x5);
colormap(gray(4)); colorbar;
clim([1 4]);
title('Classification using 5×5 Window');
axis image;

sgtitle('Synthetic Image Classification Simulation', 'FontWeight', 'bold');
