"""Re-run the four reference checks and optionally save machine-readable results.

Run from the repository root:
    python scripts/record_model_results.py
    python scripts/record_model_results.py --write docs/results
No retraining, network access, webcam capture, or dataset sampling occurs.
"""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

# Make imports work even when this script is invoked from its own directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
import scipy
from scipy.io import loadmat
from importlib.metadata import version
from app import MODEL, MODEL_ERROR, EXPORTED_MODEL
from matlab_hog import matlab_hog

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path, help="Output folder for JSON and CSV")
    args = parser.parse_args()
    if MODEL is None:
        raise SystemExit(MODEL_ERROR)
    d = loadmat(EXPORTED_MODEL, squeeze_me=True, struct_as_record=False,
                variable_names=["validationRawEyes", "validationProcessedEyes",
                  "validationHOGs", "validationLabels", "validationClasses",
                  "validationScoresAll"])
    rows = []
    for i, h in enumerate(d["validationHOGs"]):
        ref = d["validationProcessedEyes"][:, :, i]
        pred = MODEL.predict_hog(h)
        _, py = MODEL.preprocess(d["validationRawEyes"][:, :, i])
        py_h = matlab_hog(py)
        actually = MODEL.predict_hog(py_h)
        rows.append({
            "case": i+1, "folder_class": str(d["validationClasses"][i]),
            "matlab_label": str(d["validationLabels"][i]),
            "python_exact_hog_label": pred["label"],
            "python_full_pipeline_label": actually["label"],
            "matlab_label_posterior": float(d["validationScoresAll"][i, MODEL.cls.index(str(d["validationLabels"][i]))]),
            "same_input_hog_relative_l2": float(np.linalg.norm(matlab_hog(ref)-h)/np.linalg.norm(h)),
            "full_pipeline_hog_relative_l2": float(np.linalg.norm(py_h-h)/np.linalg.norm(h)),
            "normalized_pixel_mae": float(np.abs(py.astype(float)-ref.astype(float)).mean()/255),
            "full_pipeline_margin_delta": abs(actually["margin"]-pred["margin"]),
            "python_full_pipeline_confidence_percent": actually["confidence"],
        })
    report = {
        "scope": "Four exported reference cases, not an independent accuracy study.",
        "python": platform.python_version(),
        "platform": platform.system(),
        "versions": {x: version(x) for x in ["Flask", "numpy", "scipy", "opencv-python", "Pillow"]},
        "svm": {"shape": list(MODEL.sv.shape), "class_order": MODEL.cls,
                "kernel": MODEL.kernel, "kernel_scale": MODEL.scale,
                "calibrated": MODEL.is_calibrated},
        "diagnostics": MODEL.validation,
        "cases": rows,
    }
    print(json.dumps(report, indent=2))
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        (args.write/"model-parity.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        with (args.write/"reference-cases.csv").open("w", newline="", encoding="utf-8") as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
if __name__ == "__main__":
    main()
