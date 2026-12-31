# MATLAB implementation

| File | Purpose |
| --- | --- |
| BioVision_Original.m | Original supplied MATLAB webcam / eye detection / SVM inference script (preserved unchanged). |
| ExportBioVisionForPython.m | Archived numeric exporter: extracts original support vectors, alpha, labels, scaling, bias, kernel parameters, posterior calibration and reference samples. |
| TrainBioVisionModel_Reference.m | Newly reconstructed reference trainer based on the documented settings, not the original training script. It trains a **separate** model only if you supply authorized labelled images. |

## Run the original MATLAB model

Required MATLAB products: MATLAB, Image Processing Toolbox, Computer Vision Toolbox, Statistics and Machine Learning Toolbox, plus the appropriate webcam support for the original camera script. Availability depends on your installation.

1. In MATLAB Online, upload `models/BioVisionSVM.mat` to the root of MATLAB Drive.
2. Upload `BioVision_Original.m`.
3. Run it in an environment where the MATLAB webcam API is available and authorize camera access. It resolves the saved model via `matlabdrive()`.
4. The original script directly uses `predict(svmModel, hogFeat)`, not the Python numeric inference. It uses a consecutive-closed-frame threshold of 20, distinct from the short browser beep.

The original script is preserved, not tested on a live MATLAB installation during this packaging work. The website uses the pre-exported model and does **not** require MATLAB at runtime.

## Re-export only when necessary

If you deliberately need to export the same original model again, run `ExportBioVisionForPython.m` from MATLAB Drive. The optional labelled `open` and `closed` folders provide reference cases. Download the generated `BioVisionExport.mat` into a separate working location; validate before replacing the supplied export. The exporter should be treated as an archived research utility, not a guarantee of portability for arbitrary future models.

## Optional reference retraining

The exact original TrainBioVisionModel.m source was not recovered. The reference trainer reconstructs the documented configuration and uses a less leakage-prone per-source-image fold split; it still does not guarantee disjoint people or sessions. Place properly authorized eye images in open/ and closed/ under a dataset root. For example:

```matlab
TrainBioVisionModel_Reference(fullfile(matlabdrive()), fullfile(matlabdrive(),'training-output'))
```

The trainer saves `BioVisionSVM_retrained.mat` rather than overwriting the supplied historic model. Its outputs do not match the historic model by construction and it has not been executed here (no MATLAB runtime). If adapting the exporter for a retrained model, preserve independent validation samples and re-run all diagnostics before considering integration. The supplied Python regression tests specifically target the historic model.
