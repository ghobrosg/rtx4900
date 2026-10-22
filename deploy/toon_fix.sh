#!/usr/bin/env bash
# Run on the rented machine: the ToonCrafter requirements pull the GUI build of OpenCV, which needs libGL; swap it for the headless build.
export PATH=$HOME/.local/bin:$PATH
source ~/csc490/.venv_toon/bin/activate
uv pip uninstall -q opencv-python opencv_python 2>&1 | tail -1
uv pip install -q "opencv-python-headless<4.10" 2>&1 | tail -2
python -c "import cv2, numpy; print('cv2', cv2.__version__, 'numpy', numpy.__version__)"
