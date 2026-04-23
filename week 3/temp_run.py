import numpy as np
import cv2
import os

img_path = 'irabu_zhang1.bmp'
img = cv2.imread(img_path)
if img is None:
    print("Could not load image.")
    exit(1)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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

classes_stats = {}

for name, (y1, y2, x1, x2) in rois.items():
    roi_pixels = img_rgb[y1:y2, x1:x2].reshape(-1, 3).astype(np.float64)
    mean_vec = np.mean(roi_pixels, axis=0)
    cov_mat = np.cov(roi_pixels, rowvar=False)
    classes_stats[name] = {
        'mean': mean_vec,
        'cov': cov_mat,
        'inv_cov': np.linalg.inv(cov_mat),
        'det_cov': np.linalg.det(cov_mat)
    }

def ml_classify(image, stats, colors):
    h, w, c = image.shape
    pixels = image.reshape(-1, 3).astype(np.float64)
    num_pixels = pixels.shape[0]
    num_classes = len(stats)
    class_names = list(stats.keys())
    
    discriminants = np.zeros((num_pixels, num_classes))
    for i, name in enumerate(class_names):
        mean_vec = stats[name]['mean']
        inv_cov = stats[name]['inv_cov']
        det_cov = stats[name]['det_cov']
        log_det_part = -0.5 * np.log(det_cov)
        diff = pixels - mean_vec
        dist_part = -0.5 * np.einsum('ij,ji->i', diff @ inv_cov, diff.T)
        discriminants[:, i] = log_det_part + dist_part

    predicted_classes = np.argmax(discriminants, axis=1)
    classified_img = np.zeros_like(pixels, dtype=np.uint8)
    for i, name in enumerate(class_names):
        classified_img[predicted_classes == i] = colors[name]
    return classified_img.reshape(h, w, 3)

classified_result = ml_classify(img_rgb, classes_stats, colors)
cv2.imwrite('classified_result.png', cv2.cvtColor(classified_result, cv2.COLOR_RGB2BGR))
print("Classification complete, saved as classified_result.png")
