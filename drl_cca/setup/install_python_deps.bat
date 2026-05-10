@echo off
echo Installing DRL-CCA Python dependencies...
echo.

echo Step 1: Upgrading pip...
python -m pip install --upgrade pip

echo Step 2: Installing packages from requirements.txt...
pip install -r requirements.txt

echo.
echo All dependencies installed.
pause
