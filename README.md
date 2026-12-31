<h1 align="center">BioVision</h1>
<p align="center"><strong>Real-Time Eye-State Classification and Drowsiness Alert Research Prototype</strong></p>
<p align="center">
  <img alt="MATLAB" src="https://img.shields.io/badge/MATLAB-HOG%20%2B%20SVM-E27A29">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-Local%20API-222222?logo=flask">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv">
  <img alt="Experimental" src="https://img.shields.io/badge/Status-Experimental-F2A84A">
</p>

## Overview

**BioVision** is a computer-vision research prototype that uses an existing MATLAB-trained **Histogram of Oriented Gradients (HOG) + Gaussian radial basis function (RBF) support vector machine (SVM)** to classify eye regions as open or closed. It began as a MATLAB webcam-based system, then evolved into a local Python/Flask web dashboard to make the model more accessible and examine cross-environment numerical compatibility.

The web application reuses the original learned parameters. It does **not** retrain a classifier, use a replacement model, or infer labels directly from OpenCV's eye detector. Detection, classification and warning behavior are separate stages.

> **Research and demonstration use only.** Eye closure is one cue, not a complete measure of drowsiness. The system is not validated for driving, clinical diagnosis or other safety-critical decisions. Normal blinks, poor lighting or localization failures may trigger missed or false alarms.

## Project goals

- Detect and localize a candidate eye region from webcam frames or uploaded images.
- Use contrast enhancement and HOG to characterize the eye patch.
- Train and preserve an interpretable binary Gaussian-kernel SVM in MATLAB.
- Transfer the trained model to Python without retraining or changing its learned parameters.
- Quantify HOG and full-pipeline numerical parity instead of assuming compatible input dimensions guarantee identical results.
- Build a browser-based interface with live results, processing previews, an audible notification and downloadable session logs.

## System architecture

<p align="center"><img src="docs/images/architecture.png" width="90%" alt="Two-stage architecture: MATLAB training and exported numeric SVM, followed by camera, OpenCV, HOG, prediction, and dashboard in Python and Flask"></p>

### MATLAB model development

| Configuration | Historical documented value |
| --- | --- |
| Dataset labels | Open and closed eyes |
| Image preprocessing | Grayscale, 64 × 64 pixels |
| CLAHE | 8 × 8 tiles, clip limit 0.01 |
| HOG cell size | 8 × 8 pixels |
| HOG descriptor | 1,764 features |
| Data augmentation | 6 variants per source image (original + 5 augmented) |
| Classifier | Standardized Gaussian / RBF SVM |
| Box-constraint candidates | 0.1, 0.5, 1, 5, 10 |
| Model selection | Five-fold cross-validation |
| Probability calibration | MATLAB `fitPosterior` |
| Saved model | `BioVisionSVM.mat` |
| Original trained support-vector matrix | 8,110 × 1,764 |

The HOG descriptor summarizes local grayscale gradients. With an 8 × 8 grid of cells and 2 × 2-cell overlapping blocks, nine orientation bins yield **7 × 7 × 2 × 2 × 9 = 1,764 features**.

For SVM inference, an eye descriptor is standardized using the exported means and standard deviations. Similarities to the learned support vectors are evaluated with the Gaussian kernel, then combined with the saved signed coefficients and bias. The exported sigmoid posterior calibration maps the margin to the same binary class-score convention.

The native MATLAB inference code is included, alongside the original exporter and a documented reference trainer. See [MATLAB workflow](matlab/README.md).

### Dataset

The recorded historical MATLAB workflow read labelled eye images from `open/` and `closed/` folders at the MATLAB Drive root. Augmentation included brightness variation, optional blur, horizontal flipping and small crop perturbations.

The full original dataset, its exact name/source, license, participant counts and class counts were **not recovered**. The four reference crops from the original export are the only included image-level model-check examples. The support-vector count must not be interpreted as the size of the dataset.

The historical training procedure augmented images before validation; related variants may have crossed folds. The included optional reference trainer separates source-image rows during selection to reduce this leakage risk. It does not establish participant-independent performance.

[Dataset organization, provenance and validation plan](data/README.md)

## Website development and model integration

MATLAB's serialized SVM object cannot be executed directly by Python. The exporter extracts learned support vectors, labels, coefficients, bias, feature scaling parameters, the kernel scale and the fitted posterior transformation into `BioVisionExport.mat`. Python evaluates the same learned RBF decision rule. The archived model and export are included, so the website starts without a MATLAB license or an active MATLAB Online session.

| Component | Role |
| --- | --- |
| MATLAB / Computer Vision Toolbox | Native HOG, model inference workflow |
| MATLAB / Statistics and Machine Learning Toolbox | SVM training and posterior calibration |
| Python / NumPy / SciPy | Numeric model loading and RBF inference |
| Custom MATLAB-compatible HOG | Reproduce feature order, gradients, voting and block normalization |
| OpenCV | Face and eye localization, tracking and approximate CLAHE |
| Pillow | Bicubic resizing with antialiasing |
| Flask | Local HTML routes, image analysis, status, reset, log and CSV endpoints |
| HTML, CSS, JavaScript | Responsive camera dashboard, API calls, visual overlays, previews and browser beep |

<p align="center"><img src="docs/images/archived-dashboard.png" alt="Archived cropped screenshot of the BioVision web dashboard" width="72%"></p>
<p align="center"><em>Archived website screenshot from the earlier project documentation; not a new live-camera test.</em></p>

### Dashboard features

- Live webcam stream or still-image test.
- Face/eye localization with bounding boxes and short last-known-eye tracking.
- Enhanced and 64 × 64 processed-eye previews.
- Stabilization over the last three valid predictions.
- Predicted eye state, corresponding fitted posterior (when applicable), closed-eye frame count and per-inference processing time.
- Model-parity and readiness status, no-eye / unverified behavior, browser alarm toggle, session reset and CSV download.
- Local-only Flask server; web frames are processed in memory, not saved to disk. Session counters are local to the running process and shared by tabs; this is not a multi-user production service.

The browser's short beep is illustrative and can sound even for an ordinary blink; it differs from the 20-consecutive-frame threshold in the archived MATLAB script. There is no hardware buzzer or certified warning logic.

## Model verification and experimental results

<p align="center"><img src="docs/images/reference-eye-outputs.png" width="96%" alt="Four exported MATLAB reference eye cases with actual raw and processed input arrays"></p>
<p align="center"><em>Original reference images and MATLAB output posteriors; not live webcam screenshots or independent test accuracy.</em></p>

The archived v1.3.1 model was rechecked during repository preparation using Python 3.12.16, NumPy 1.26.4, SciPy 1.17.0, OpenCV 4.10.0.84 and Pillow 13.0.0.

| Experiment | Observed result |
| --- | ---: |
| MATLAB/Python SVM labels on identical MATLAB HOG | 4/4 agreement |
| Full reference pipeline label agreement | 4/4 |
| Same-image HOG relative L2 error (max) | 2.08 × 10⁻⁷ |
| Normalized preprocessing pixel MAE (max) | 0.015190 |
| Complete pipeline HOG relative error (max) | 0.079774 |
| SVM decision-margin difference (max) | 0.09855 |
| Software regression tests | 9/9 passed |
| Overall | **EXPERIMENTAL** |

The HOG result is close numerical agreement on the same processed inputs. The complete pipeline still shows a measurable enhancement mismatch (about 7.98% relative HOG error), even though all four predicted labels match. This is a compatibility smoke test on two open and two closed cases, **not 100% accuracy**. Independent performance and live-browser/camera safety are unverified.

[Detailed experimental verification](docs/results/README.md) · [Machine-readable JSON](docs/results/model-parity.json) · [Reference case CSV](docs/results/reference-cases.csv)

## Getting started — Windows / VS Code

Install Python **3.11 or 3.12** (ensure the command `python` works). Open the project root in VS Code, run these commands in its PowerShell terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_cv2.py
.\.venv\Scripts\python.exe diagnose_model.py
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:5000** in Chrome or Edge. Allow camera access when prompted. If the page reports `EXPERIMENTAL`, that is expected with this model. Start the camera or select Test image. Stop with Ctrl+C in the terminal. You can also double-click `RUN_WINDOWS.bat`.

To run tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/record_model_results.py
```

OpenCV installation issue? See [Windows troubleshooting](FIX_OPENCV_WINDOWS.md).

## Repository structure

```text
biovision-drowsiness-monitor/
├── app.py
├── matlab_hog.py
├── diagnose_model.py
├── verify_cv2.py
├── requirements.txt
├── RUN_WINDOWS.bat
├── matlab/
│   ├── BioVision_Original.m
│   ├── ExportBioVisionForPython.m
│   ├── TrainBioVisionModel_Reference.m
│   └── README.md
├── models/
│   ├── BioVisionSVM.mat
│   ├── BioVisionExport.mat
│   └── SHA256SUMS.txt
├── templates/index.html
├── static/
│   ├── app.js
│   └── styles.css
├── data/README.md
├── docs/
│   ├── images/
│   ├── results/
│   ├── paper/
│   ├── architecture.dot
│   └── SOURCES.md
├── scripts/record_model_results.py
├── tests/test_biovision.py
├── .gitignore
├── .gitattributes
├── GITHUB_UPLOAD.md
└── README.md
```

Both model files are original binary assets. They are intentionally included for a runnable **private** repository; the raw training dataset, camera captures, virtual environment and session export files are not tracked.

The website requires its Python server for inference; it cannot run as a complete application from a static GitHub Pages deployment. GitHub stores the code, documentation and results; a separately configured and properly secured backend would be needed for public hosting.

## Limitations and future scope

- Obtain dataset provenance, consent and independent participant-level evaluation.
- Improve CLAHE/preprocessing equivalence and verify on more than four reference cases.
- Expand eye localization robustness for glasses, low illumination, head pose and motion.
- Evaluate duration-aware closure and event metrics rather than interpreting isolated closures as drowsiness.
- Validate real-browser, camera, audio and cross-platform behavior. No automotive or safety certification exists.

## Contributors and academic context

**Original BioVision project / code:** Shreeya Joshi and Shubhan S. Telang.

**Archived academic project manuscript:** Shubhan S. Telang, Arnav Kadam and Parth Boke; project guide Dr. Nayana Mahajan, Vidyalankar Institute of Technology, Mumbai. These are the credits documented on the respective source artifacts and should be confirmed with the contributors before release.

[Archived IEEE-style manuscript (PDF)](docs/paper/BioVision_IEEE_6_Page_Paper.pdf) — academic draft, not a publication or acceptance claim.

[Source provenance and changes](docs/SOURCES.md) · [GitHub upload instructions](GITHUB_UPLOAD.md)

**Sharing:** Keep this repo private until model/data/image rights, code ownership and publication permissions have been confirmed. The supplied numeric export embeds four eye crops; do not distribute these or the research manuscript without appropriate authorization. No open-source license is assigned here.
