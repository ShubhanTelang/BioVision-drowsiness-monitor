# Fix missing OpenCV functions on Windows — Python 3.11.9

Your exported MATLAB SVM and HOG reference checks pass. The `cv2` package
being imported is incomplete or conflicted (`cv2.CascadeClassifier` missing).
This is a **Python installation problem**, not evidence that SVM training failed.

In **PowerShell**, from the project root directory, run:

```powershell
.\.venv\Scripts\python.exe verify_cv2.py
```

Pay attention to `cv2 file:` and the OpenCV distributions. If `cv2 file:`
is in your project directory rather than `.venv\Lib\site-packages`,
rename/remove the conflicting local `cv2.py` file or `cv2` directory.

## Clean reinstall into THIS project's virtual environment

Close the app, then run these **one by one**:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
```

Pip may leave an orphaned `cv2` folder after conflicting distributions
are removed. The following removes **only this project's virtualenv copy**:

```powershell
Remove-Item -Recurse -Force .\.venv\Lib\site-packages\cv2 -ErrorAction SilentlyContinue
```

```powershell
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --force-reinstall "numpy==1.26.4" "opencv-python==4.10.0.84"
```

Verify **before** running `app.py`:

```powershell
.\.venv\Scripts\python.exe verify_cv2.py
.\.venv\Scripts\python.exe diagnose_model.py
.\.venv\Scripts\python.exe app.py
```

Expected OpenCV check: all required functions present, cascade XML exists.
The SVM diagnostic may still report `experimental` because Python enhancement
is not bit-identical to MATLAB; that status is separate from the OpenCV error.

If the cv2 folder is missing after pip reinstall, or import still points
outside `.venv`, run:

```powershell
.\.venv\Scripts\python.exe -m pip show opencv-python
.\.venv\Scripts\python.exe -m pip check
```

Do not overwrite `models/BioVisionSVM.mat` or `models/BioVisionExport.mat`.
