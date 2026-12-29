@echo off
cd /d "%~dp0"
python Smart_Parking_Team.py classic
if errorlevel 1 pause
