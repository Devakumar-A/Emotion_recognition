@echo off
title NeuroSense Auto-Installer & Launcher

echo ========================================================
echo   NEUROSENSE SETUP WIZARD
echo ========================================================
echo.
echo [1/2] Checking and Installing Required Libraries...
echo       (This may take a few minutes the first time)
echo.

:: Install all required libraries
pip install flask firebase-admin torch numpy scipy scikit-learn requests

echo.
echo ========================================================
echo [2/2] Starting NeuroSense Application...
echo ========================================================
echo.

:: Run the Python App
python app.py

:: Keep window open if it crashes
pause