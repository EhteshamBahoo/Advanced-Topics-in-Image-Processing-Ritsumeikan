import nbformat as nbf

nb = nbf.v4.new_notebook()

text = """\
# Maximum Likelihood Classification of Satellite Images
In this notebook, we classify the satellite image (`irabu_zhang1.bmp`) using the Maximum Likelihood Classification algorithm.
"""

code1 = """\
import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load the image
img_path = 'irabu_zhang1.bmp'
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 6))
plt.imshow(img_rgb)
plt.title('Original Image')
plt.axis('off')
plt.show()
"""

text2 = """\
## 1. Define Training Regions of Interest (ROIs)
We visually identify four distinct classes in the image: Water, Vegetation, Sand/Beach, and Bare Land/Roads. We will define rectangular bounding boxes for each to extract training pixels.
"""

code2 = """\
# Define ROI coordinates as [y1, y2, x1, x2]
# Water: Top-left area
# Vegetation: Bottom-center area
# Sand/Beach: Top-right coastal edge
# Bare Land: Right side

rois = {
    'Water': [50, 100, 50, 100],
    'Vegetation': [250, 300, 150, 200],
    'Sand': [20, 70, 280, 310],
    'Bare Land': [100, 150, 350, 400]
}

colors = {
    'Water': [0, 0, 255],        # Blue
    'Vegetation': [0, 255, 0],   # Green
    'Sand': [255, 255, 0],       # Yellow
    'Bare Land': [255, 0, 0]     # Red
}

# Visualize the ROIs
img_rois = img_rgb.copy()
for name, (y1, y2, x1, x2) in rois.items():
    cv2.rectangle(img_rois, (x1, y1), (x2, y2), colors[name], 2)

plt.figure(figsize=(8, 6))
plt.imshow(img_rois)
plt.title('Training ROIs')
plt.axis('off')
plt.show()
"""

text3 = """\
## 2. Compute Mean and Covariance for Each Class
"""

code3 = """\
classes_stats = {}

for name, (y1, y2, x1, x2) in rois.items():
    # Extract pixels for the current ROI
    roi_pixels = img_rgb[y1:y2, x1:x2].reshape(-1, 3).astype(np.float64)
    
    # Calculate Mean vector
    mean_vec = np.mean(roi_pixels, axis=0)
    
    # Calculate Covariance matrix
    cov_mat = np.cov(roi_pixels, rowvar=False)
    
    classes_stats[name] = {
        'mean': mean_vec,
        'cov': cov_mat,
        'inv_cov': np.linalg.inv(cov_mat),
        'det_cov': np.linalg.det(cov_mat)
    }
    
    print(f"--- {name} ---")
    print(f"Mean: {mean_vec}")
    print(f"Covariance Matrix:\\n{cov_mat}\\n")
"""

text4 = """\
## 3. Maximum Likelihood Classification Algorithm
The discriminant function is given by:
$g_i(x) = -0.5 \\ln |\\Sigma_i| - 0.5 (x - \\mu_i)^T \\Sigma_i^{-1} (x - \\mu_i)$
"""

code4 = """\
def ml_classify(image, stats, colors):
    h, w, c = image.shape
    pixels = image.reshape(-1, 3).astype(np.float64)
    num_pixels = pixels.shape[0]
    
    num_classes = len(stats)
    class_names = list(stats.keys())
    
    # Array to hold discriminant values for each class
    discriminants = np.zeros((num_pixels, num_classes))
    
    for i, name in enumerate(class_names):
        mean_vec = stats[name]['mean']
        inv_cov = stats[name]['inv_cov']
        det_cov = stats[name]['det_cov']
        
        # Calculate log determinant part
        log_det_part = -0.5 * np.log(det_cov)
        
        # Calculate distance part: (x - u)^T * Inv(Cov) * (x - u)
        diff = pixels - mean_vec
        # Using einsum to vectorize the matrix multiplication for all pixels
        dist_part = -0.5 * np.einsum('ij,ji->i', diff @ inv_cov, diff.T)
        
        discriminants[:, i] = log_det_part + dist_part

    # Find the class with the maximum discriminant value
    predicted_classes = np.argmax(discriminants, axis=1)
    
    # Create the classified image
    classified_img = np.zeros_like(pixels, dtype=np.uint8)
    for i, name in enumerate(class_names):
        classified_img[predicted_classes == i] = colors[name]
        
    return classified_img.reshape(h, w, 3)

classified_result = ml_classify(img_rgb, classes_stats, colors)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].imshow(img_rgb)
axes[0].set_title('Original Image')
axes[0].axis('off')

axes[1].imshow(classified_result)
axes[1].set_title('Maximum Likelihood Classification Result')
axes[1].axis('off')

# Custom legend for the classified image
import matplotlib.patches as mpatches
legend_patches = [mpatches.Patch(color=np.array(colors[name])/255., label=name) for name in colors]
axes[1].legend(handles=legend_patches, loc='upper right', bbox_to_anchor=(1.25, 1))

plt.tight_layout()
plt.show()

# Save the classified image
cv2.imwrite('classified_result.png', cv2.cvtColor(classified_result, cv2.COLOR_RGB2BGR))
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text),
    nbf.v4.new_code_cell(code1),
    nbf.v4.new_markdown_cell(text2),
    nbf.v4.new_code_cell(code2),
    nbf.v4.new_markdown_cell(text3),
    nbf.v4.new_code_cell(code3),
    nbf.v4.new_markdown_cell(text4),
    nbf.v4.new_code_cell(code4)
]

with open('MLC_Classification.ipynb', 'w') as f:
    nbf.write(nb, f)
