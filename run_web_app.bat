@echo off
echo Starting Attendance System Web Application...
cd /d %~dp0
.venv\Scripts\python.exe app.py
pause