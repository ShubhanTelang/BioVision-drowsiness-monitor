"""Local regression tests against the original exported MATLAB model."""
import io
import unittest
from pathlib import Path
import cv2
import numpy as np
from scipy.io import loadmat

from app import app, MODEL, MODEL_ERROR, OPENCV_ERROR, EXPORTED_MODEL
from matlab_hog import matlab_hog


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if MODEL is None:
            raise RuntimeError(f"Could not load supplied export: {MODEL_ERROR}")
        cls.ref = loadmat(EXPORTED_MODEL, squeeze_me=True, struct_as_record=False,
                          variable_names=["validationProcessedEyes", "validationHOGs",
                                          "validationLabels", "validationRawEyes"])

    def test_model_dimensions_and_calibration(self):
        self.assertEqual(MODEL.sv.shape, (8110, 1764))
        self.assertEqual(MODEL.cls, ["open", "closed"])
        self.assertTrue(MODEL.is_calibrated)

    def test_original_svm_reference_labels(self):
        for h, label in zip(self.ref["validationHOGs"], self.ref["validationLabels"]):
            with self.subTest(label=label):
                pred = MODEL.predict_hog(h)
                self.assertEqual(pred["label"], str(label))
                self.assertTrue(0 <= pred["confidence"] <= 100)

    def test_matlab_hog_on_identical_input(self):
        for i, h in enumerate(self.ref["validationHOGs"]):
            candidate = matlab_hog(self.ref["validationProcessedEyes"][:, :, i])
            self.assertEqual(candidate.shape, (1764,))
            self.assertLess(np.linalg.norm(candidate-h)/np.linalg.norm(h), 1e-6)

    def test_full_pipeline_reference_agreement(self):
        for i, label in enumerate(self.ref["validationLabels"]):
            _, processed = MODEL.preprocess(self.ref["validationRawEyes"][:, :, i])
            pred = MODEL.predict_hog(matlab_hog(processed))
            self.assertEqual(pred["label"], str(label))
        self.assertEqual(MODEL.validation["parity"], "experimental")
        self.assertTrue(MODEL.inference_enabled)
        self.assertFalse(MODEL.inference_verified)

    def test_constant_image_hog_is_finite(self):
        vec = matlab_hog(np.zeros((64, 64), dtype=np.uint8))
        self.assertEqual(vec.shape, (1764,))
        self.assertTrue(np.isfinite(vec).all())
        self.assertTrue((vec == 0).all())


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.client.post("/api/reset")

    def test_model_status(self):
        self.assertFalse(OPENCV_ERROR)
        status = self.client.get("/api/status").get_json()
        self.assertTrue(status["ready"])
        self.assertTrue(status["inference_enabled"])
        self.assertEqual(status["parity"]["parity"], "experimental")

    def test_home_and_assets(self):
        for path in ("/", "/static/app.js", "/static/styles.css"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                response.close()
        self.assertIn(b"BioVision", self.client.get("/").data)

    def test_invalid_upload(self):
        self.assertEqual(self.client.post("/api/analyze").status_code, 400)
        self.assertEqual(self.client.post("/api/analyze", data={
            "frame": (io.BytesIO(b"not an image"), "bad.jpg")}).status_code, 400)

    def test_blank_image_no_eye_and_reset_export(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        ok, png = cv2.imencode(".png", blank)
        self.assertTrue(ok)
        res = self.client.post("/api/analyze", data={
            "frame": (io.BytesIO(png.tobytes()), "blank.png"), "source": "upload"})
        self.assertEqual(res.status_code, 200)
        result = res.get_json()
        self.assertEqual(result["label"], "no_eye")
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["frames"], 1)
        self.assertEqual(len(self.client.get("/api/log").get_json()), 1)
        csv = self.client.get("/api/export")
        self.assertIn(b"no_eye", csv.data)
        self.assertEqual(self.client.post("/api/reset").status_code, 200)
        self.assertEqual(self.client.get("/api/log").get_json(), [])


if __name__ == "__main__":
    unittest.main()
