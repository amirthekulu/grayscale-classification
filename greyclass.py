# %% AMIR HASHEMI - SHIRAZ UNIVERSITY OF TECHNOLOGY
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from skimage import io, color, img_as_float
from scipy.ndimage import gaussian_filter

# ==========================================================
# === Local Function: classify_window ======================
# ==========================================================
def classify_window(noisy_image, mu, window_size):
    M, N = noisy_image.shape
    border = window_size // 2
    padded = np.pad(noisy_image, border, mode='edge')
    classified = np.zeros((M, N))
    num_classes = len(mu)

    for i in range(M):
        for j in range(N):
            # Extract local window
            window = padded[i:i + 2 * border + 1, j:j + 2 * border + 1]
            min_distance = np.inf
            best_class_value = mu[0]

            # Compute SSD distance to each class mean
            for k in range(num_classes):
                distance = np.sum((window - mu[k]) ** 2)
                if distance < min_distance:
                    min_distance = distance
                    best_class_value = mu[k]
            classified[i, j] = best_class_value

    return classified


# ==========================================================
# === 1. Load and preprocess real image ====================
# ==========================================================
print('Loading and preparing image...')

# Open file dialog
Tk().withdraw()
filename = filedialog.askopenfilename(title='uplaod image here')
if not filename:
    raise ValueError('No image selected.')

# Read and convert to grayscale
img = io.imread(filename)
if img.ndim == 3:
    img_gray = color.rgb2gray(img_as_float(img))
else:
    img_gray = img_as_float(img)

M, N = img_gray.shape

# ==========================================================
# === 2. Add Gaussian noise ================================
# ==========================================================
print('Adding Gaussian noise...')
sigma = 0.0   # Adjust noise level (0.1 = moderate)
noisy_image = img_gray + sigma * np.random.randn(M, N)
noisy_image = np.clip(noisy_image, 0, 1)  # clamp to [0, 1]

# ==========================================================
# === 3. Define classification parameters ==================
# ==========================================================
print('Setting up classifier...')
num_classes = 4
mu = np.linspace(0, 1, num_classes)  # class means evenly spaced between 0 and 1

classified_3x3 = classify_window(noisy_image, mu, 3)
classified_5x5 = classify_window(noisy_image, mu, 5)

# ==========================================================
# === 4. Quantization Error Display ========================
# ==========================================================
print('\n=== CLASSIFICATION SUMMARY ===')

# Quantize the original grayscale image using mu
bins = np.linspace(0, 1, num_classes + 1)
indices = np.digitize(img_gray, bins) - 1
indices = np.clip(indices, 0, num_classes - 1)
original_quantized = mu[indices]

error_3x3 = np.mean((classified_3x3 - original_quantized) ** 2)
error_5x5 = np.mean((classified_5x5 - original_quantized) ** 2)

print(f'3x3 MSE: {error_3x3:.4f}')
print(f'5x5 MSE: {error_5x5:.4f}')

# ==========================================================
# === 5. Display all results ===============================
# ==========================================================
print('Displaying all results in subplots...')

fig, axs = plt.subplots(2, 2, figsize=(9, 7))

axs[0, 0].imshow(img_gray, cmap='gray')
axs[0, 0].set_title('Original Grayscale Image')
axs[0, 0].axis('off')

axs[0, 1].imshow(noisy_image, cmap='gray')
axs[0, 1].set_title(f'Noisy Image (σ = {sigma})')
axs[0, 1].axis('off')

axs[1, 0].imshow(classified_3x3, cmap='gray')
axs[1, 0].set_title(f'3×3 Classification (MSE={error_3x3:.4f})')
axs[1, 0].axis('off')

axs[1, 1].imshow(classified_5x5, cmap='gray')
axs[1, 1].set_title(f'5×5 Classification (MSE={error_5x5:.4f})')
axs[1, 1].axis('off')

plt.suptitle('Image Classification Simulation (Noise & Windowed Smoothing)', fontweight='bold')
plt.tight_layout()
plt.show()

print('\nSimulation complete. Results displayed in subplots.')
