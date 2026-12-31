# Dataset documentation

The original MATLAB training pipeline used two labelled eye-image directories at the root of MATLAB Drive, with image subfolders read recursively:

```text
dataset/
├── open/
│   └── <authorized open-eye images>
└── closed/
    └── <authorized closed-eye images>
```

These directories supply image labels; they are **not** generic driving-video or drowsiness labels. The documented historical training routine created an original plus five augmented versions of each source image using brightness changes, occasional blur, horizontal mirroring and small crop perturbations. It resized grayscale images to 64 × 64 and applied CLAHE using 8 × 8 tiles and clip limit 0.01, then computed a 1,764-dimensional HOG vector and trained a standardized Gaussian/RBF SVM.

## What is known and what is not

- Number of training classes: **2** (open, closed).
- Augmentation factor: **6** per original image.
- Model: 8,110 support vectors, each of 1,764 features. Support-vector count is **not** the dataset size.
- Available reference material: four 128 × 128 raw eye crops and their 64 × 64 MATLAB-processed images, labels, scores and HOG vectors embedded in the supplied numeric model export.
- Dataset name, original source/URL, license, image counts, subject counts, train/test split counts and historical cross-validation accuracy were not recovered from the available materials.
- The reference crops came from the original data folders. They are **not** an independent test set.

The full original dataset is not included. Do not assume it is a particular public dataset or redistribute third-party eye images without confirming their license, consent and provenance. Use private local `data/open/` and `data/closed/` if needed; both folders are ignored by Git. For MATLAB Online, use the corresponding root folders in MATLAB Drive. The website does not require the training dataset once the numeric export is present.

## Recommended future validation

Document participant groups and acquisition conditions (lighting, camera, glasses, head pose); hold out distinct participants **before** augmentation; track both valid and no-eye frames. Report class-level precision/recall/F1, confusion matrix, false alarm rate and event-based latency only after a properly designed independent evaluation. Never use reference-smoke-test agreement as field accuracy.
