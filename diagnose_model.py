"""Print SVM model-export status and numeric MATLAB/Python compatibility.

Run from project root: .venv\\Scripts\\python.exe diagnose_model.py
This does not retrain the SVM or alter any files.
"""
from pathlib import Path
import json
from app import MODEL, MODEL_ERROR, ORIGINAL_MODEL, EXPORTED_MODEL, OPENCV_ERROR

print("\nBIOVISION MODEL CHECK")
print("Original MATLAB-trained file:", ORIGINAL_MODEL, "exists:", ORIGINAL_MODEL.exists())
print("Python-readable model export:", EXPORTED_MODEL, "exists:", EXPORTED_MODEL.exists())
if MODEL is None:
    print("LOAD FAILED:", MODEL_ERROR)
    raise SystemExit(1)
print("Original SVM support vector matrix:", MODEL.sv.shape)
print("Original classes / order:", MODEL.cls)
print("SVM kernel / scale:", MODEL.kernel, MODEL.scale)
print("Chosen Python HOG extractor:", MODEL.hog_method)
print("Reference test:", json.dumps(MODEL.validation, indent=2))
if MODEL.inference_verified:
    print("NUMERICAL SMOKE CHECK PASSED (4 examples). Webcam accuracy still unverified.")
elif MODEL.inference_enabled:
    print("EXPERIMENTAL INFERENCE ENABLED: exact HOG, approximate CLAHE; 4/4 labels match, but this does not establish real-world accuracy.")
else:
    print("INFERENCE DISABLED: one or more MATLAB reference tests did not pass.")

if OPENCV_ERROR:
    print("\nOPENCV ENVIRONMENT FAILED (independent of the trained MATLAB SVM):")
    print(OPENCV_ERROR)
    print(r"Run: .\.venv\Scripts\python.exe verify_cv2.py")
    print("Follow: FIX_OPENCV_WINDOWS.md")
    raise SystemExit(2)
