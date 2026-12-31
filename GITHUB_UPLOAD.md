# Upload BioVision to GitHub — Windows / VS Code

## 1. Prepare GitHub

Create a **new private repository** under your own account named `biovision-drowsiness-monitor`. Do not select Add README, .gitignore or license; the package already contains these project files. This procedure assumes a newly created, empty repository. The example account is ShubhanTelang; replace it if your repository URL differs.

The two original MAT files are approximately 50.4 and 62.2 MiB each. Both are individually below GitHub's 100 MiB per-file hard limit for normal Git; a warning for files above 50 MiB is expected. The ZIP itself is larger than 100 MiB: **do not commit the ZIP**. Extract it and commit the individual files. Keep the repository private while you confirm team/data/publication rights.

## 2. Extract and open

Download the archive as BioVision_GitHub_Complete.zip into Downloads. Open PowerShell:

```powershell
cd "$HOME\Downloads"
Expand-Archive -LiteralPath ".\BioVision_GitHub_Complete.zip" -DestinationPath ".\BioVision_GitHub"
cd ".\BioVision_GitHub\biovision-drowsiness-monitor"
code .
```

If you used Windows Extract All instead, open the actual extracted **inner project folder** containing app.py, README.md and models/ in VS Code. Run the rest from there. If a folder already exists, choose a fresh destination rather than overwriting old work.

## 3. Test before pushing

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_cv2.py
.\.venv\Scripts\python.exe diagnose_model.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000, allow camera access and try the camera. The model should load with EXPERIMENTAL parity. Ctrl+C stops Flask. No MATLAB re-export needed.

## 4. Initialize and push to your **empty** GitHub repo

```powershell
git init -b main
git add .
git status --short
git commit -m "Add BioVision MATLAB SVM, Flask dashboard and research documentation"
git remote add origin https://github.com/ShubhanTelang/biovision-drowsiness-monitor.git
git push -u origin main
```

Review the list after git add: both MAT files and source/doc files should appear; .venv, caches, private datasets and the ZIP should not. Authenticate to GitHub when prompted. If your repo was already initialized online, use the workflow below instead — never force-push.

## Alternative: if an online repository already exists

Clone it first from Downloads. Use a separate destination:

```powershell
cd "$HOME\Downloads"
git clone https://github.com/ShubhanTelang/biovision-drowsiness-monitor.git BioVision-clone
cd BioVision-clone
code .
```

If it contains only GitHub's initial README or license, review before copying. With the ZIP extracted as in Step 2, you may copy its project files into the clone (this replaces files of the same name, including a placeholder README). Do not do this if real project work is already present; merge carefully instead.

```powershell
$source = "$HOME\Downloads\BioVision_GitHub\biovision-drowsiness-monitor"
Get-ChildItem -LiteralPath $source -Force | Where-Object { $_.Name -notin @('.git','.venv','__pycache__') } | Copy-Item -Destination (Get-Location).Path -Recurse -Force
git status --short
git add .
git commit -m "Add BioVision research project and documentation"
git push origin HEAD
```

Do not copy a local .git folder or initialize Git again inside a clone.

## 5. Future changes

```powershell
git status
git add .
git commit -m "Update BioVision"
git push
```

## About setting

Description: MATLAB-trained HOG–RBF SVM eye-state classifier with a Python/Flask real-time computer vision dashboard and reproducible model-parity diagnostics.

Topics: matlab, computer-vision, opencv, hog, svm, flask, python, eye-state-classification, drowsiness-detection, machine-learning, research-project

GitHub Pages alone cannot execute the Flask backend; local demos use http://127.0.0.1:5000. Confirm sharing permissions before publicizing the model, eye imagery, draft paper, and team code.
