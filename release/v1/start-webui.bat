@echo off
setlocal DisableDelayedExpansion
title OmegaHIP
rem Accept either a model file or a models directory.
set "WEBUI_GGUF=%~f1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-webui.ps1"
if errorlevel 1 (
  pause
  exit /b 1
)
