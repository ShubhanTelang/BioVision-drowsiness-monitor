"""BioVision Studio: local web interface for a MATLAB-trained HOG + RBF SVM.

Runs only on localhost. No frame is stored. The supplied numeric export
contains the existing MATLAB-trained SVM; no re-export or training is
necessary for this delivery. See README.md and matlab/ExportBioVisionForPython.m.
"""
from __future__ import annotations

import base64
import csv
import io
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

# Avoid enormous per-frame thread-start overhead on machines using OpenBLAS.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from scipy.io import loadmat
from PIL import Image
from matlab_hog import matlab_hog

BASE = Path(__file__).resolve().parent
EXPORTED_MODEL = BASE / "models" / "BioVisionExport.mat"
ORIGINAL_MODEL = BASE / "models" / "BioVisionSVM.mat"
MAX_IMAGE_BYTES = 3_500_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES


class BioVisionClassifier:
    def __init__(self, path: Path):
        d = loadmat(str(path), squeeze_me=True, struct_as_record=False)
        def arr(name, dtype=np.float64):
            return np.asarray(d[name], dtype=dtype)
        def matlab_string(x):
            if isinstance(x, str):
                return x
            if isinstance(x, bytes):
                return x.decode("utf-8")
            if isinstance(x, np.ndarray):
                return "".join(str(t) for t in x.ravel())
            return str(x)

        self.sv = np.ascontiguousarray(arr("supportVectors"))
        self.alpha = arr("alpha").reshape(-1)
        self.y = arr("supportVectorLabels").reshape(-1)
        self.signed_coef = self.alpha * self.y
        self.mu = arr("mu").reshape(-1)
        self.sigma = arr("sigma").reshape(-1)
        self.sigma[self.sigma == 0] = 1.0
        self.bias = float(arr("bias"))
        self.scale = float(arr("kernelScale"))
        self.sv_norm = np.einsum("ij,ij->i", self.sv, self.sv)
        self.cls = [matlab_string(x).strip() for x in np.asarray(d["classNames"], dtype=object).ravel()]
        self.img_size = tuple(int(x) for x in arr("imgSize").ravel())
        self.cell_size = tuple(int(x) for x in arr("hogCellSize").ravel())
        self.clahe_clip = float(arr("claheClip"))
        self.clahe_tiles = tuple(int(x) for x in arr("claheTiles").ravel())
        self.kernel = matlab_string(d["kernelFunction"])
        if self.sv.shape[1] != len(self.mu) or self.sv.shape[1] != len(self.sigma):
            raise ValueError("SVM arrays are inconsistent. Re-run the MATLAB exporter.")
        if self.sv.shape[0] != self.signed_coef.size:
            raise ValueError("SVM support vector count does not match dual coefficients.")
        if len(self.cls) != 2 or self.scale <= 0:
            raise ValueError("Expected a two-class SVM with a positive RBF scale.")
        if self.img_size != (64,64) or self.cell_size != (8,8):
            raise ValueError("Unexpected image/HOG settings; adapt pipeline first.")
        if self.kernel.lower() not in {"gaussian", "rbf"}:
            raise ValueError(f"Unsupported SVM kernel: {self.kernel}")
        self.post_grid = arr("posteriorRaw").reshape(-1) if "posteriorRaw" in d else np.array([])
        self.post_probs = arr("posteriorPositive").reshape(-1) if "posteriorPositive" in d else np.array([])
        self.sigmoid_coeffs = None
        # fitPosterior may be serialized as a char string, not a MATLAB function
        # handle. Preserve the learned calibration (A, B) from @ (S) sigmoid(S,A,B).
        transform = matlab_string(d.get("scoreTransformName", ""))
        match = re.search(r"sigmoid\(S,\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\)", transform)
        if match:
            self.sigmoid_coeffs = (float(match.group(1)), float(match.group(2)))
        self.is_calibrated = bool(self.sigmoid_coeffs is not None or
             (self.post_grid.size >= 100 and self.post_probs.size == self.post_grid.size))
        self.validation = self._validate_reference(d)
        self.hog_method = "matlab_compatible"
        # MATLAB HOG itself is numerically reproduced. CLAHE isn't bit-exact;
        # only permit EXPLICITLY EXPERIMENTAL inference if all MATLAB-labeled
        # reference examples agree and decision margins are not displaced much.
        self.inference_verified = self.validation["parity"] == "confirmed"
        self.inference_enabled = self.validation["parity"] in {"confirmed", "experimental"}

    @staticmethod
    def hog_features(gray: np.ndarray, method: str):
        if method != "matlab_compatible":
            raise ValueError("Use matlab_compatible HOG only for this SVM.")
        return matlab_hog(gray)

    def predict_hog(self, feat: np.ndarray):
        feat = np.asarray(feat, dtype=np.float64).reshape(-1)
        if feat.size != self.mu.size:
            raise ValueError(f"HOG features: expected {self.mu.size}, got {feat.size}")
        # MATLAB stores the support vectors in standardized feature space.
        z = (feat - self.mu) / self.sigma
        dot = self.sv @ z
        d2 = np.maximum(self.sv_norm + np.dot(z,z) - 2 * dot, 0)
        kernel = np.exp(-d2 / (self.scale * self.scale))
        margin = float(np.dot(self.signed_coef, kernel) + self.bias)
        prob = None
        if self.is_calibrated:
            if self.sigmoid_coeffs is not None:
                a, b = self.sigmoid_coeffs
                # P(classNames[1]) = 1/(1+exp(a * margin + b))
                t = np.clip(a * margin + b, -700, 700)
                p = float(1 / (1 + np.exp(t)))
            else:
                p = float(np.interp(margin, self.post_grid, self.post_probs))
            prob = max(0, min(1, p))
            index = int(prob >= 0.5)
            confidence = (prob if index == 1 else 1 - prob) * 100
        else:
            index = int(margin >= 0)
            confidence = None  # No fabricated probability from raw margin.
        return {"label": self.cls[index].lower(), "confidence": confidence,
                "margin": margin}

    def _validate_reference(self, d):
        """Separate exact HOG proof from approximate real-world preprocessing.

        Four exported source images are a smoke test, NOT an accuracy study.
        Explicitly surface that distinction in diagnostics and dashboard.
        """
        result = {"selected_extractor": "matlab_compatible", "parity": "unverified",
                  "reason": "No usable MATLAB validation set.", "n_samples": 0,
                  "n_classes": 0, "max_image_mae": None,
                  "max_matlab_image_hog_relative_error": None,
                  "max_hog_relative_error": None, "max_margin_delta": None,
                  "matlab_svm_labels_match": None, "full_pipeline_labels_match": None,
                  "errors": []}
        fields = ("validationRawEyes", "validationProcessedEyes", "validationHOGs",
                  "validationLabels", "validationClasses")
        if any(name not in d for name in fields):
            result["reason"] = "Use the included MATLAB exporter to generate four examples."
            return result
        def cube(name, size):
            x = np.asarray(d[name], dtype=np.uint8)
            if x.ndim == 2: x = x[..., None]
            if x.ndim != 3 or x.shape[:2] != (size,size):
                raise ValueError(f"{name} has invalid size: {x.shape}")
            return x
        raw = cube("validationRawEyes",128)
        target = cube("validationProcessedEyes",64)
        feats = np.atleast_2d(np.asarray(d["validationHOGs"], dtype=np.float64))
        def text_class(x):
            return str(np.asarray(x).reshape(-1)[0]).strip().lower()
        labels = [text_class(x) for x in np.asarray(d["validationLabels"], dtype=object).reshape(-1)]
        classes = [text_class(x) for x in np.asarray(d["validationClasses"], dtype=object).reshape(-1)]
        n = raw.shape[2]
        result["n_samples"] = n
        result["n_classes"] = len(set(classes))
        if (n < 4 or len(set(classes)) != 2 or len(labels) != n or
            target.shape[2] != n or feats.shape != (n,self.sv.shape[1])):
            result["reason"] = "Need two open and two closed MATLAB reference examples."
            return result
        image_errors=[]; matlab_hog_errors=[]; full_hog_errors=[]
        model_matches=[]; pipeline_matches=[]; margin_deltas=[]
        for i in range(n):
            ref_pred = self.predict_hog(feats[i])
            model_matches.append(ref_pred["label"] == labels[i])
            ref_hog = self.hog_features(target[:,:,i], "matlab_compatible")
            matlab_hog_errors.append(float(np.linalg.norm(ref_hog-feats[i]) /
                                                 (np.linalg.norm(feats[i])+1e-10)))
            _, produced = self.preprocess(raw[:,:,i])
            image_errors.append(float(np.mean(np.abs(produced.astype(float)-target[:,:,i].astype(float)))/255))
            feat = self.hog_features(produced, "matlab_compatible")
            full_hog_errors.append(float(np.linalg.norm(feat-feats[i]) /
                                              (np.linalg.norm(feats[i])+1e-10)))
            py_pred = self.predict_hog(feat)
            pipeline_matches.append(py_pred["label"] == labels[i])
            margin_deltas.append(abs(py_pred["margin"]-ref_pred["margin"]))
        result.update(max_image_mae=round(max(image_errors),6),
                      max_matlab_image_hog_relative_error=round(max(matlab_hog_errors),9),
                      max_hog_relative_error=round(max(full_hog_errors),6),
                      max_margin_delta=round(max(margin_deltas),5),
                      matlab_svm_labels_match=all(model_matches),
                      full_pipeline_labels_match=all(pipeline_matches))
        if not all(model_matches):
            result["errors"].append("Exported SVM did not reproduce MATLAB reference labels.")
        if max(matlab_hog_errors)>0.001:
            result["errors"].append("MATLAB HOG implementation differs on saved processed images.")
        if not all(pipeline_matches):
            result["errors"].append("Python complete-pipeline labels differ from MATLAB.")
        if max(image_errors)>=0.03:
            result["errors"].append("Image enhancement MAE exceeds 3%.")
        if max(margin_deltas)>0.35:
            result["errors"].append("SVM decision margin differs too much from MATLAB.")
        if result["errors"]:
            result["parity"] = "needs_review"
            result["reason"] = " ".join(result["errors"]) + " Live predictions are blocked."
        elif max(full_hog_errors)<0.02:
            result["parity"] = "confirmed"
            result["reason"] = "Numerical smoke tests passed on four MATLAB reference images (not a field accuracy estimate)."
        else:
            result["parity"] = "experimental"
            result["reason"] = ("MATLAB HOG matches numerically and the trained SVM agrees on all four "
                "reference labels. However, Python CLAHE differs from MATLAB and full-pipeline "
                "features are NOT numerically identical; live results are EXPERIMENTAL. "
                "Test diverse camera images before relying on alarms.")
        return result

    def preprocess(self, eye_bgr: np.ndarray):
        """Approximate original GUI: CLAHE(4x4) -> gamma1.1 -> bicubic -> CLAHE(8x8).

        MATLAB imresize uses antialiasing for downsampling. Pillow's bicubic
        resampler matches its output much more closely than cv2.INTER_CUBIC.
        OpenCV clip settings determined using exported numerical samples; they
        are NOT a mathematical equivalence to MATLAB ClipLimit=0.01.
        """
        gray = cv2.cvtColor(eye_bgr,cv2.COLOR_BGR2GRAY) if eye_bgr.ndim==3 else eye_bgr
        gray = np.asarray(gray,dtype=np.uint8)
        enhanced = cv2.createCLAHE(clipLimit=3.0,tileGridSize=(4,4)).apply(gray)
        enhanced = np.rint((enhanced.astype(np.float64)/255.0)**1.1 * 255.0).clip(0,255).astype(np.uint8)
        resized = np.asarray(Image.fromarray(enhanced).resize((64,64),Image.Resampling.BICUBIC))
        processed = cv2.createCLAHE(clipLimit=8.0,tileGridSize=(8,8)).apply(resized)
        return enhanced, processed


MODEL = None
MODEL_ERROR = ""
if EXPORTED_MODEL.exists():
    try:
        MODEL = BioVisionClassifier(EXPORTED_MODEL)
        print("[BioVision] Exported MATLAB SVM loaded: ", MODEL.sv.shape)
        print("[BioVision] Parity result:", MODEL.validation)
    except Exception as exc:
        MODEL_ERROR = str(exc)
        print("[BioVision] MODEL ERROR:", MODEL_ERROR)
else:
    MODEL_ERROR = "Run matlab/ExportBioVisionForPython.m in MATLAB Online, then download BioVisionExport.mat into models/."

# Cascade detection is needed for the WEBSITE, but not for testing the
# exported MATLAB SVM. A broken cv2 install must not hide successful model
# diagnostics behind an unrelated AttributeError.
OPENCV_ERROR = ""
FACE_DETECTOR = EYE_DETECTOR = FALLBACK_EYE_DETECTOR = None
if not hasattr(cv2, "CascadeClassifier"):
    OPENCV_ERROR = (
        "OpenCV was imported without CascadeClassifier (incomplete or "
        "conflicting cv2 installation). Run verify_cv2.py, then follow "
        "FIX_OPENCV_WINDOWS.md."
    )
else:
    try:
        CASCADE = Path(cv2.data.haarcascades)
        FACE_DETECTOR = cv2.CascadeClassifier(str(CASCADE / 'haarcascade_frontalface_default.xml'))
        EYE_DETECTOR = cv2.CascadeClassifier(str(CASCADE / 'haarcascade_lefteye_2splits.xml'))
        FALLBACK_EYE_DETECTOR = cv2.CascadeClassifier(str(CASCADE / 'haarcascade_eye.xml'))
        if any(det.empty() for det in (FACE_DETECTOR, EYE_DETECTOR, FALLBACK_EYE_DETECTOR)):
            OPENCV_ERROR = "OpenCV Haar cascade data is missing; follow FIX_OPENCV_WINDOWS.md."
    except Exception as exc:
        OPENCV_ERROR = f"OpenCV face/eye detectors could not be initialized: {exc}"
if OPENCV_ERROR:
    print("[BioVision] OPENCV ERROR:", OPENCV_ERROR)

lock = threading.Lock()
# Serialize detection/tracker state across threaded local requests.
analysis_lock = threading.Lock()
recent = deque(maxlen=3)
events = deque(maxlen=10000)
start_time = time.time()
frame_index = 0
counts = {"open": 0, "closed": 0, "no_eye": 0, "unverified": 0}
# Small tracker: remember last detected eye rectangle relative to face. This is
# preferable to inventing a new eye position based on a fixed forehead offset.
eye_track = {"relative": None, "misses": 0}


def process_frame(img: np.ndarray, log=True):
    global frame_index
    tick = time.perf_counter()
    h,w = img.shape[:2]
    # Scale very large uploaded images to protect latency and memory.
    if max(h,w)>1200:
        ratio=1200/max(h,w)
        img=cv2.resize(img,(int(w*ratio),int(h*ratio)))
        h,w=img.shape[:2]
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    smaller = cv2.resize(gray,(0,0),fx=0.5,fy=0.5, interpolation=cv2.INTER_AREA)
    boxes = FACE_DETECTOR.detectMultiScale(smaller,scaleFactor=1.13,minNeighbors=4,minSize=(35,35))
    face_box = None
    eye_box = None
    enhanced=None
    processed=None
    raw_label="no_eye"
    confidence=None
    if len(boxes):
        bx=max(boxes, key=lambda bb: int(bb[2])*int(bb[3]))
        fx,fy,fw,fh=(int(v*2) for v in bx)
        fx=max(0,fx);fy=max(0,fy)
        fw=min(fw,w-fx);fh=min(fh,h-fy)
        face_box=[fx,fy,fw,fh]
        face=gray[fy:fy+fh,fx:fx+fw]
        upper=face[:max(1,int(fh*.57)),:]
        candidates=EYE_DETECTOR.detectMultiScale(upper,scaleFactor=1.08,minNeighbors=3,
                                                minSize=(max(12,fw//10),max(10,fh//12)))
        if not len(candidates):
            candidates=FALLBACK_EYE_DETECTOR.detectMultiScale(upper,scaleFactor=1.1,
                                   minNeighbors=4,minSize=(max(12,fw//10),max(10,fh//12)))
        eye_roi = None
        if len(candidates):
            # Prefer a detected eye; track its normalized location through brief
            # closed-eye intervals where the Haar detector often loses the eye.
            cx,cy,cw,ch=sorted(candidates,key=lambda b:(int(b[1])>fh*.10, int(b[2])*int(b[3])),reverse=True)[0]
            eye_roi=(fx+int(cx),fy+int(cy),int(cw),int(ch))
            eye_track["relative"]=(float(cx)/fw,float(cy)/fh,float(cw)/fw,float(ch)/fh)
            eye_track["misses"]=0
        elif eye_track["relative"] is not None and eye_track["misses"] < 8:
            eye_track["misses"] += 1
            rx,ry,rw,rh=eye_track["relative"]
            eye_roi=(fx+int(rx*fw),fy+int(ry*fh),int(rw*fw),int(rh*fh))
        else:
            eye_track["relative"] = None
        if eye_roi is not None:
            ex,ey,ew,eh=eye_roi
            ex=max(0,ex);ey=max(0,ey);ew=min(ew,w-ex);eh=min(eh,h-ey)
            if ew>16 and eh>9:
                eye_box=[ex,ey,ew,eh]
                crop=img[ey:ey+eh,ex:ex+ew]
                enhanced,processed=MODEL.preprocess(crop)
                if MODEL.inference_enabled:
                    hog=MODEL.hog_features(processed,MODEL.hog_method)
                    pred=MODEL.predict_hog(hog)
                    raw_label=pred["label"]
                    confidence=pred["confidence"]
                else:
                    raw_label="unverified"  # Never emit an unvalidated alarm.
    else:
        eye_track["relative"] = None
        eye_track["misses"] = 0

    with lock:
        if raw_label in {"open","closed"}:
            recent.append(raw_label)
        else:
            recent.clear()  # stale results must not vote when the eye is lost
        if not recent:
            verdict = "unverified" if raw_label == "unverified" else "no_eye"
        else:
            verdict="closed" if sum(x=="closed" for x in recent)>len(recent)/2 else "open"
            # A majority verdict may not be the most recent raw prediction;
            # don't attach a conflicting raw SVM confidence percentage.
            if verdict != raw_label:
                confidence = None
        if log:
            frame_index+=1
            counts[verdict]+=1
            events.append({"frame":frame_index, "time":time.strftime("%H:%M:%S"),
                          "verdict":verdict,"confidence":round(confidence,1) if confidence is not None else None})
        current_frame=frame_index
        n_events=len(events)
        totals=dict(counts)

    def png_image(arr):
        if arr is None: return None
        arr=cv2.resize(arr,(192,115),interpolation=cv2.INTER_NEAREST)
        success,encoded=cv2.imencode('.png',arr)
        return 'data:image/png;base64,'+base64.b64encode(encoded).decode('ascii') if success else None
    return {"ok":True, "label":verdict,"raw_label":raw_label,
            "confidence":round(confidence,1) if confidence is not None else None,
            "face":face_box,"eye":eye_box,"w":w,"h":h,
            "enhanced":png_image(enhanced),"processed":png_image(processed),
            "latency_ms":round((time.perf_counter()-tick)*1000,1),
            "frames":current_frame,"totals":totals,"history_count":n_events}


@app.get('/')
def home():
    return render_template('index.html')


@app.get('/api/status')
def status():
    return jsonify({"ready":MODEL is not None and not OPENCV_ERROR,
        "opencv_ready":not bool(OPENCV_ERROR),
        "opencv_error":OPENCV_ERROR,
        "inference_verified": bool(MODEL.inference_verified) if MODEL else False,
        "inference_enabled": bool(MODEL.inference_enabled) if MODEL else False,
        "message":MODEL_ERROR,
        "model":"BioVisionSVM.mat (exported numeric parameters)" if MODEL else None,
        "num_support_vectors":int(MODEL.sv.shape[0]) if MODEL else None,
        "parity":MODEL.validation if MODEL else None,
        "calibrated":bool(MODEL.is_calibrated) if MODEL else False,
        "original_present":ORIGINAL_MODEL.exists()})


@app.post('/api/analyze')
def analyze():
    if OPENCV_ERROR:
        return jsonify({"ok":False,"error":OPENCV_ERROR}),503
    if MODEL is None:
        return jsonify({"ok":False,"error":MODEL_ERROR}),503
    f=request.files.get('frame')
    if f is None:
        return jsonify({"ok":False,"error":"Missing image 'frame'."}),400
    buf=np.frombuffer(f.read(MAX_IMAGE_BYTES+1),dtype=np.uint8)
    if buf.size>MAX_IMAGE_BYTES:
        return jsonify({"ok":False,"error":"Image too large."}),413
    img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 2:
        return jsonify({"ok":False,"error":"Invalid or too-small image file."}),400
    try:
        with analysis_lock:
            # A still-image test must not inherit a previous webcam eye location
            # or be outvoted by the monitor’s previous classifications.
            if request.form.get("source") == "upload":
                with lock:
                    recent.clear()
                    eye_track["relative"] = None
                    eye_track["misses"] = 0
            return jsonify(process_frame(img))
    except Exception as exc:
        return jsonify({"ok":False,"error":f"Analysis failed: {exc}"}),500


@app.post('/api/reset')
def reset():
    global frame_index,start_time
    with analysis_lock, lock:
        recent.clear(); events.clear();frame_index=0
        eye_track["relative"] = None
        eye_track["misses"] = 0
        for key in counts:counts[key]=0
        start_time=time.time()
    return jsonify({"ok":True})


@app.get('/api/log')
def log():
    with lock:
        return jsonify(list(events)[-80:][::-1])


@app.get('/api/export')
def export_csv():
    with lock:
        rows=list(events)
    output=io.StringIO()
    writer=csv.writer(output)
    writer.writerow(['Frame','Time','Eye Verdict','Confidence (%)'])
    for row in rows:
        writer.writerow([row['frame'],row['time'],row['verdict'],
                         row['confidence'] if row['confidence'] is not None else ''])
    return Response(output.getvalue(),mimetype='text/csv',
                    headers={'Content-Disposition':'attachment; filename="biovision_session.csv"'})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok":False,"error":"Image exceeded the size limit."}),413


if __name__=='__main__':
    if OPENCV_ERROR:
        raise SystemExit("[BioVision] Cannot start camera: " + OPENCV_ERROR)
    print('\n  BioVision Studio — http://127.0.0.1:5000\n')
    app.run(host='127.0.0.1',port=5000,debug=False,threaded=True)
