@echo off
echo =====================================
echo Animal Sound Research Framework
echo PhD Research Project by Lily
echo Activating Conda Environment...
echo =====================================

REM Initialize conda for command prompt
call conda init cmd.exe

REM Activate the sound environment
call conda activate sound

REM Set environment variables to suppress warnings
set AUDIOREAD_SUPPRESS_WARNINGS=1
set LIBROSA_CACHE_DIR=cache
set PYTHONWARNINGS=ignore

echo.
echo Conda environment 'sound' activated successfully!
echo Environment activated. Running main.py...
echo This may take 1-4 hours depending on your hardware.
echo.

REM Run the main research framework
python main.py

echo.
echo Research framework execution completed.
echo Conda environment: sound
pause