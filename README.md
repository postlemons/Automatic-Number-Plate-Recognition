# Car License Plate Image-Processing Detection

> **Kernel:** Python 3 (ipykernel)

## 1. Introduction:

This project focuses on developing a robust computer vision pipeline for **Automatic Number Plate Recognition (ANPR)**. Using the OpenCV library, the system processes vehicle images to locate license plates and isolate individual alphanumeric characters.

## 2. Objectives

*   **Automated Localization:** Develop an algorithm to accurately detect and crop license plates from various vehicle images.
*   **Image Enhancement:** Apply digital image processing techniques like CLAHE and bilateral filtering to handle environmental challenges like shadows or low contrast.
*   **Character Segmentation:** Isolate individual alphanumeric characters from the detected plate using Otsu's binarization and morphological cleaning.
*   **Quantitative Evaluation:** Measure localization success using Intersection over Union (IoU) metrics against ground-truth annotations.

## 3. Methodology Overview

1. **Preprocessing:** Grayscale conversion and optimized Median Filtering for noise reduction.
2. **Smoothing:** Spatial Domain Gaussian Blur to preserve edge integrity.
3. **Edge Detection:** Canny Edge Detection for thin, precise boundary outlines.
4. **Localization:** Custom Edge-Density scoring to distinguish plates from vehicle textures (like grilles).
5. **Enhancement:** Bilateral filtering and CLAHE for local contrast improvement.
6. **Binarization:** Otsu's thresholding followed by morphological opening to clean character strokes.
7. **Segmentation:** Contour-based character extraction and normalization to 40x60 resolution.
8. **Evaluation:** Batch processing with IoU calculation to validate performance.

Each step is analyzed individually in the following sections to demonstrate its effect on the final detection result.

### 3.1 Getting Started
We began by downloading the license plate dataset and setting up our development environment. In the following sections, we will walk through each stage of the pipeline—from raw image to character segmentation—using `Cars0.png` as our primary sample while simultaneously validating the logic across a larger batch for statistical robustness.

<img width="1589" height="1963" alt="image" src="https://github.com/user-attachments/assets/3257ad05-b83d-4fb6-9be2-a9fcedaf8b1a" />


## 3.2 Converting the sample to gray scale
Color images are typically represented using three channels: Red, Green, and Blue. However, for many digital image processing tasks, working with a grayscale image is more efficient because it reduces computational complexity and focuses only on intensity information. In car plate detection, the structural information such as edges, plate boundaries, and character shapes is more important than color information. Therefore, grayscale conversion is a necessary preprocessing step. This will achieve
- Reduces image complexity from 3 channels to 1 channel.
- Preserves structural and intensity information needed for further processing.
- Simplifies filtering, enhancement, and edge detection operations.
- Prepares all dataset images for consistent preprocessing.

<img width="1589" height="1963" alt="image" src="https://github.com/user-attachments/assets/23d9ea58-802e-4c8c-acbc-8943edce48a9" />


## 3.3 Noise Reduction Using Median Filtering
Real-world vehicle images often contain different types of noise caused by camera sensors, compression, environmental conditions, or illumination variations. Noise can reduce the visibility of the license plate and create unwanted details that interfere with later steps such as edge detection, and segmentation.

To address this issue, a noise reduction step is applied after grayscale conversion to achieve the following:

- Reduces unwanted noise in the image.
- Preserves edges better than simple averaging filters.
- Improves the quality of the image before enhancement and edge detection.
- Makes the plate region more stable for later processing steps.

<img width="1589" height="1963" alt="image" src="https://github.com/user-attachments/assets/6a7fe54e-15ab-4cf4-b884-743e03c3a214" />


## 3.4 Gaussian Blur vs. Frequency Domain Filtering

Before detecting edges, we must handle high-frequency noise that can cause 'false edges.' We primarily use **Gaussian Blur (Spatial Domain Filtering)** to achieve:

*   Effectively removes pixel-level noise while preserving the larger structural components of the license plate.
*   Computational Efficiency as spatial convolution is fast and more straightforward.
*   Smooth gradient that helps algorithms like Canny find the true center of an edge.


<img width="1182" height="325" alt="image" src="https://github.com/user-attachments/assets/0b3c2c52-68fd-4140-80b2-f296ddc39baa" />

### Analysis: Why Spatial Gaussian Blur?

We selected **Spatial Domain Gaussian Blur** over Frequency Domain filtering for several key reasons:

*   **Edge Integrity:** It smooths noise while preserving the sharp boundaries of the license plate, which is vital for later edge detection.
*   **Efficiency:** Spatial convolution is faster and more direct than performing multiple Fourier Transforms (FFT/IFFT).
*   **Clean Results:** It avoids 'ringing' artifacts that can occur with frequency filters, ensuring a cleaner image for character segmentation.

### Why not Frequency Domain?
While the **Fourier Transform (Frequency Domain)** allows for precise filtering of specific frequency bands, it is often overkill for ANPR (Automatic Number Plate Recognition). It is better suited for periodic noise (like stripes or grids). For general sensor noise, Gaussian Blur provides similar results with significantly less mathematical complexity.

<img width="1589" height="1963" alt="image" src="https://github.com/user-attachments/assets/8efbd1a9-c304-4294-bd30-168b35706128" />


## 3.5 Edge Detection with Canny vs. Sobel

After preprocessing and blurring, edge detection is critical for identifying plate boundaries. Two primary edge detection methods are **Canny Edge Detection** and **Sobel Edge Detection**. While both are effective, Canny is preferred for ANPR applications because it produces cleaner, single-pixel thin edges which are significantly easier for contour-finding algorithms to process.

<img width="1182" height="325" alt="image" src="https://github.com/user-attachments/assets/678636d4-5f18-4991-92be-c6a09d4ecf27" />

### Analysis: Canny vs. Sobel

We selected **Canny Edge Detection** as our primary method for these key reasons:

*   **Edge Thinning:** Canny produces edges that are only one pixel wide (Non-Maximum Suppression), which is essential for accurate contour detection and rectangular plate fitting.
*   **Connectivity:** The Hysteresis Thresholding step connects weak edges to strong ones, ensuring that the boundary of the license plate remains a continuous line rather than broken segments.
*   **Noise Robustness:** Canny's internal Gaussian filtering and dual-thresholding significantly reduce false positives from background textures and lighting variations compared to Sobel.
*   **Clean Geometry:** Sobel gradients often produce thick, blurry edges that make it difficult for the algorithm to calculate the precise geometric properties (aspect ratio, solidity) of the license plate.

## 3.6 Contour Detection For License Plate Localization

After extracting clean edges using Canny edge detection, the next critical step is **contour detection**—identifying connected edge pixels to locate the rectangular plate region. OpenCV's `cv2.findContours()` function analyzes the binary edge image and returns all closed shapes, which we then filter to isolate the license plate.

### Why Contour Detection?

*   **Shape-Based Localization:** Contours represent the outline of objects in the image. License plates are rectangular shapes with distinct boundaries that stand out from surrounding vehicle features.
*   **Automated Plate Isolation:** Instead of manually scanning the image, contour detection automatically locates all potential objects and lets us filter for plate-like characteristics.
*   **Prep for Character Segmentation:** Once we isolate the plate region, we can crop it precisely for the next stage—extracting individual characters.

<img width="1589" height="1963" alt="image" src="https://github.com/user-attachments/assets/4257e616-7bb6-4332-8fc1-0b8688cf50fd" />

## 3.7 Upscaling and Denoising Cropped Plates

After extracting and cropping the license plate, the next step is to **upscale small plates and denoise** to prepare for character segmentation. This ensures adequate resolution and removes noise artifacts while preserving critical character edges.

### Why Upscaling and Denoising?

*   **Resolution Enhancement:** Small cropped plates lack sufficient pixels for accurate character extraction. Upscaling to ~300px width ensures morphological operations can detect individual characters reliably.
*   **Noise Removal:** Bilateral filtering smooths camera sensor noise and compression artifacts while preserving sharp character boundaries—essential for accurate Black-Hat morphology extraction.

<img width="1589" height="1937" alt="image" src="https://github.com/user-attachments/assets/e04d9a6c-d91e-41c0-bc17-4c939c4b701d" />

## 3.8 Contrast Enhancement and Binarization (CLAHE + Otsu)

After denoising, the plate image is enhanced using **CLAHE** to improve local contrast, then **Otsu thresholding** converts it into a clean binary image. A small **morphological opening** removes speckle noise and isolates character strokes more clearly for segmentation.

### Why CLAHE, Otsu, and Morphological Cleaning?

*   **Local Contrast Boost:** CLAHE highlights faint characters under uneven lighting without over‑amplifying noise.
*   **Automatic Thresholding:** Otsu selects an optimal global threshold to separate text from background.
*   **Noise Suppression:** Morphological opening removes tiny artifacts while preserving character shapes.

<img width="1589" height="220" alt="image" src="https://github.com/user-attachments/assets/09aa4f60-c47d-4812-b7a1-fa5e05bd4f1e" />

## 3.9 Character Segmentation Using Contours

After binarization and cleanup, we locate individual characters by detecting contours on the plate mask. Each contour is filtered by size and aspect ratio to keep only character‑like regions, then sorted left‑to‑right for reading order. If the original plate image is provided, bounding boxes are drawn for visualization.

### Why Contour‑Based Filtering?

*   **Shape Constraints:** Height, width, area, and aspect ratio rules reject noise and non‑character blobs.
*   **Reading Order:** Sorting by x‑coordinate preserves the natural left‑to‑right sequence.
*   **Visual Verification:** Overlayed boxes provide quick feedback on segmentation quality.

<img width="1189" height="242" alt="image" src="https://github.com/user-attachments/assets/3123d46d-68b8-4714-8b2d-212311a56a61" />
<img width="949" height="176" alt="image" src="https://github.com/user-attachments/assets/59b4deee-463e-4ca8-8dee-e7435429526d" />


## 3.10 System Evaluation with Intersection over Union (IoU)

To quantify localization accuracy, we compare the predicted license plate box against the ground‑truth annotation using **IoU**. The ground‑truth box is read from the dataset’s XML file, and the overlap score indicates how well the detected plate aligns with the labeled plate.

### Why IoU Evaluation?

*   **Objective Accuracy Metric:** IoU provides a standard, numeric measure of bounding‑box quality.
*   **Ground‑Truth Comparison:** XML annotations supply the exact labeled plate region for fair evaluation.
*   **Easy Pass/Fail Logic:** Scores above a threshold (e.g., 0.5) indicate acceptable localization.

<details>
<summary>Output</summary>

```
Detected: (241, 118, 185, 64)
Ground Truth: (226, 125, 193, 48)
Evaluation IoU Score: 0.680

```
</details>

## 4. Challenges & Limitations

While the classical computer vision pipeline performs well under standard conditions, relying on hardcoded geometric and morphological heuristics inherently introduces edge-case vulnerabilities. Analyzing these failures highlights clear pathways for future enhancement.

### Key Failure Cases & Future Improvements

* **Environmental Clutter:** Radiator grilles, bumper vents, and stickers share similar edge densities and geometric profiles as license plates, leading to false positives. *Improvement:* Integrate lightweight machine learning classifiers (e.g., SVMs) to verify the actual presence of text within the localized box.
* **Perspective Distortion:** Strongly angled or skewed plates fail strict aspect ratio and bounding box constraints. *Improvement:* Implement contour corner detection combined with perspective warping (homography) to flatten the plate before segmentation.
* **Extreme Illumination:** Heavy shadows, direct sun glare, or night-time exposures can cause global thresholding to fuse characters with the background. *Improvement:* Transition entirely to localized adaptive thresholding or utilize homomorphic filtering to mathematically normalize lighting.
* **Non-Standard Formats:** Multi-line plates or uniquely sized international plates often fall outside the expected morphological and bounding box constraints. *Improvement:* Apply dynamic, region-based contour grouping (like DBSCAN) to cluster letters organically rather than relying on rigid, pre-defined plate ratios.

## 5. Final Results & Dataset Evaluation

To validate the robustness of our classical computer vision pipeline, we evaluated the system against a diverse dataset of sample images. The performance metrics for each image are aggregated in the final results table below.

<img width="1528" height="7190" alt="image" src="https://github.com/user-attachments/assets/0bdeb40c-55ed-4f66-8e4f-e3b1d6af5f90" />

<details>
<summary>OVERALL SYSTEM EVALUATION</summary>

| Image | Plate | Chars | IoU Score |
| :--- | :---: | :---: | :---: |
| Cars0.png | Yes | 10 | 0.680 |
| Cars288.png | Yes | 6 | 0.971 |
| Cars104.png | Yes | 0 | 0.000 |
| Cars149.png | Yes | 7 | 0.900 |
| Cars201.png | Yes | 7 | 0.906 |
| Cars252.png | Yes | 6 | 0.857 |
| Cars134.png | Yes | 6 | 0.869 |
| Cars235.png | Yes | 10 | 0.812 |
| Cars212.png | Yes | 9 | 0.836 |
| Cars327.png | Yes | 8 | 0.907 |
| Cars258.png | Yes | 0 | 0.843 |
| Cars415.png | Yes | 1 | 0.867 |
| Cars34.png | Yes | 0 | 0.447 |
| Cars239.png | Yes | 9 | 0.831 |
| Cars368.png | Yes | 3 | 0.822 |
| Cars205.png | No | 0 | 0.000 |
| Cars116.png | Yes | 2 | 0.217 |
| Cars187.png | Yes | 6 | 0.753 | 
```
OVERALL SYSTEM EVALUATION
Total Images: 18
Mean IoU Score: 0.696
Accuracy Percentage: 69.55%
```
</details>

## 6. Conclusion

In this project, we successfully built a complete Automatic Number Plate Recognition (ANPR) pipeline from scratch, demonstrating the power of classical computer vision without relying on deep learning models.

### Summary of Achievements

* **Robust Pipeline:** Engineered a multi-stage system using ensemble edge detection, morphological operations, and CLAHE to localize plates and segment characters.
* **Advanced Heuristics:** Eliminated false positives (e.g., grilles and bumpers) by implementing custom Edge Density Scoring.
* **Mathematical Validation:** Quantified localization accuracy against human ground-truth data using Intersection over Union (IoU) metrics.

### Lessons Learned

* **Hardcoding is Brittle:** Strict geometric constraints and global filters fail easily in unconstrained environments; localized adaptability is key.
* **Standardization is Crucial:** Normalizing data (e.g., resizing plates to a standard width) proved just as important as the extraction algorithms themselves.
* **Classical CV vs. AI:** Classical methods offer complete transparency, but require meticulous mathematical tuning to handle real-world edge cases.
