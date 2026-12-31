"""Standalone cv2 installation diagnostic. Does not import BioVision/app.py."""
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

print('Python executable:',sys.executable)
print('Python version:',sys.version.split()[0])
for dist in ('opencv-python','opencv-python-headless',
             'opencv-contrib-python','opencv-contrib-python-headless','numpy'):
    try:
        print(f'{dist}:',importlib.metadata.version(dist))
    except importlib.metadata.PackageNotFoundError:
        print(f'{dist}: not installed')
print('cv2 import spec:', importlib.util.find_spec('cv2'))
try:
    import cv2
    print('cv2 file:', getattr(cv2,'__file__',None))
    print('cv2 version:',getattr(cv2,'__version__','MISSING'))
    required=('HOGDescriptor','CascadeClassifier','createCLAHE',
              'cvtColor','resize','imdecode')
    missing=[name for name in required if not hasattr(cv2,name)]
    print('OpenCV missing functions:',missing or '(none)')
    if not missing:
        cascade_file=Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'
        print('Cascade XML exists:',cascade_file.exists(),str(cascade_file))
    else:
        print('FIX NEEDED: Follow FIX_OPENCV_WINDOWS.md.')
        raise SystemExit(2)
except Exception as exc:
    print('OpenCV import failed:',repr(exc))
    print('FIX NEEDED: Follow FIX_OPENCV_WINDOWS.md.')
    raise SystemExit(2)
