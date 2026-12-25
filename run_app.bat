@echo off
rem Double-click to start the Banknote Recognition desktop app.
cd /d "%~dp0"
rem The Python environment lives inside the project (.venv), so this works wherever the folder is.
start "" "%~dp0.venv\Scripts\pythonw.exe" -m banknote_recognition.app %*
