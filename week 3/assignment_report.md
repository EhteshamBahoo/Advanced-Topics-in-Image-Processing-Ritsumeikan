# Satellite Image Classification Report

## (1) Purpose
The purpose of this assignment is to perform Maximum Likelihood Classification on a provided satellite image (`irabu_zhang1.bmp`). By utilizing the principles of the Maximum Likelihood classifier, we aim to automatically categorize different regions of the image into distinct land cover classes based on their color properties, demonstrating an understanding of supervised classification techniques in remote sensing.

## (2) Method and Algorithm
The classification is based on the Maximum Likelihood Classification (MLC) algorithm, which assumes that the statistics for each class in each band are normally distributed and calculates the probability that a given pixel belongs to a specific class. 

The steps are as follows:
1. **Define Classes and Training Data:** Four distinct classes were visually identified from the satellite image: **Water** (Blue), **Vegetation** (Green), **Sand** (Yellow), and **Bare Land** (Red). Rectangular Regions of Interest (ROIs) were extracted for each class to serve as training samples.
2. **Compute Class Statistics:** For each class $i$, the mean color vector $\mu_i$ and the covariance matrix $\Sigma_i$ were computed from the pixels within its respective ROI.
3. **Discriminant Function:** The probability of a pixel $x$ belonging to class $i$ is calculated using the discriminant function:
   $$g_i(x) = -0.5 \ln |\Sigma_i| - 0.5 (x - \mu_i)^T \Sigma_i^{-1} (x - \mu_i)$$
4. **Classification:** Every pixel in the image was evaluated against the discriminant function for all four classes. Each pixel was then assigned to the class that produced the highest $g_i(x)$ value.

## (3) Results
The classification successfully separated the image into the four designated categories:
- **Water:** The oceanic areas, including both shallow reef regions and deeper water, were predominantly classified correctly.
- **Vegetation:** The forested areas along the coastline were accurately identified.
- **Sand:** The bright beach areas situated between the water and vegetation were successfully isolated.
- **Bare Land:** Inland areas, including roads and open fields, were classified into this category.
The output image (`classified_result.png`) displays the categorized regions effectively, showing a strong visual correlation with the original satellite imagery.

## (4) Program
The implementation of the algorithm has been written in Python and is provided in the attached `MLC_Classification.ipynb` file. The code uses `numpy` for efficient matrix operations and `cv2` / `matplotlib` for image processing and visualization.
