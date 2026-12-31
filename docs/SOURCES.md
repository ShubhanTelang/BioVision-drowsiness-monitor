# Provenance and release notes

| Item | Source and status |
| --- | --- |
| App, model, numeric export, original MATLAB scripts | Recovered `BioVision_Studio_MATLAB_SVM_Fixed_v1.3.1_OpenCV_Fix.zip` in the user's previous project files. |
| Earlier attachment | `BioVision_Studio_VSCode_Project(1).zip` contains the same original trained model (SHA-256 match), but no numeric export and older feature code. Superseded by v1.3.1. |
| Original model artifacts | Both binary files preserved byte-for-byte; hashes in [model checksum file](../models/SHA256SUMS.txt). |
| Architecture figure | New diagram of documented and implemented offline training + local deployment. |
| Archived eye outputs and diagnostic screenshot | Original figures supplied alongside the academic paper. |
| Archived dashboard | Prior project screenshot (cropped). Not a new screenshot of this build. |
| Report | [Archived six-page IEEE-style academic manuscript](paper/BioVision_IEEE_6_Page_Paper.pdf), not asserted to be published or accepted. |
| Benchmark evidence | Current JSON/CSV and regression output generated using the original exported model. |
| Training script | Reconstructed reference based on recorded training configuration; original historical TrainBioVisionModel.m file was not located. |
| Original contributors | Shreeya Joshi and Shubhan S. Telang per original project archive. |
| Academic manuscript | Shubhan S. Telang, Arnav Kadam and Parth Boke; guide Dr. Nayana Mahajan, per supplied report. These differ from the original code authors. |

The historical manuscript describes MATLAB training and v1.3.1 parity results; no claim is made about a publication venue, DOI, or final submission status. Confirm attribution with the team before public release.

## Changes in this repository package

- Restored the newer matching export + MATLAB-compatible HOG code and OpenCV installation diagnostic.
- Kept both original .mat files unchanged, fixed the HOG standalone diagnostic's absolute path, and recorded exact checksums.
- Serialized local frame analysis/reset operations and cleared tracking/voting state for isolated uploaded-image tests; rejected invalid/tiny input.
- Prevented overlapping camera blob captures in the browser and tagged isolated image uploads.
- Pinned primary dependencies to versions used in the numerical test environment; added a reproducible result exporter and nine regressions.
- Added README, architecture diagram, reference results, dataset documentation, training reference and upload instructions.
- The historical raw training dataset and earlier MATLAB capture variants that save webcam screenshots are intentionally excluded. The original non-saving MATLAB script is retained.

This is intended as a **private research repository**. The export embeds four eye crops; the full model, unpublished manuscript and team materials require appropriate permissions to publish. No new open-source license is asserted.
