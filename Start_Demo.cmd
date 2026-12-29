@echo off
cd /d "%~dp0"
python Smart_Parking_Team.py
if errorlevel 1 pause
