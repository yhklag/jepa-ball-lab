@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -E -s -B server.py
if errorlevel 1 pause
