@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Corn Leaf - Offline Demo
cd /d "%~dp0"
set "ROOT=%CD%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
set "UI_DIR=%ROOT%\corn_leaf_ui"
set "API_DIR=%ROOT%"
if not exist "%API_DIR%\api.py" set "API_DIR=%ROOT%\..\classification_leaf_corn_api"
for %%I in ("%API_DIR%") do set "API_DIR=%%~fI"

if not exist "%PYTHON%" goto missing_python
if not exist "%UI_DIR%\app.py" goto missing_ui
if not exist "%API_DIR%\api.py" goto missing_api
if not exist "%API_DIR%\inference.py" goto missing_api
if not exist "%API_DIR%\outputs\checkpoints\step0_corn_gate_effnet_b0_v2.pt" goto missing_models
if not exist "%API_DIR%\outputs\checkpoints\step1_classifier_effnet_b0.pt" goto missing_models
if not exist "%API_DIR%\outputs\checkpoints\step23_multidisease_resnet34_unet_512.pt" goto missing_models

rem Require free ports so an older server is never mistaken for this demo.
powershell.exe -NoProfile -Command "$busy=Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -in 8000,8501 }; if ($busy) { $busy | Select-Object LocalAddress,LocalPort,OwningProcess | Format-Table; exit 1 }; exit 0"
if errorlevel 1 goto busy_ports

set "CORN_PREDICTION_URL=http://127.0.0.1:8000/predict"
set "NO_PROXY=127.0.0.1,localhost"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "PYTHONUTF8=1"

echo [1/3] Starting API and loading local checkpoints...
start "Corn Leaf API - keep open" /D "%API_DIR%" "%PYTHON%" -m uvicorn api:app --host 127.0.0.1 --port 8000
call :wait_http http://127.0.0.1:8000/openapi.json
if errorlevel 1 goto startup_error

echo [2/3] Starting Streamlit...
start "Corn Leaf UI - keep open" /D "%UI_DIR%" "%PYTHON%" -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false
call :wait_http http://127.0.0.1:8501/
if errorlevel 1 goto startup_error

echo [3/3] Opening browser...
start "" "http://127.0.0.1:8501/"
echo.
echo Local demo: http://127.0.0.1:8501/
echo LAN links - choose the address of the active Wi-Fi or Ethernet adapter:
powershell.exe -NoProfile -Command "Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.|0\.)' -and $_.AddressState -eq 'Preferred' } | ForEach-Object { Write-Host ($_.InterfaceAlias + ': http://' + $_.IPAddress + ':8501/') }"
echo.
echo Keep both server windows open during the demo.
echo To stop the demo, press Ctrl+C in each server window.
echo Only share the LAN link on a trusted local network.
pause
exit /b 0

:wait_http
powershell.exe -NoProfile -Command "$deadline=(Get-Date).AddSeconds(180); do { try { $r=Invoke-WebRequest -UseBasicParsing -Uri '%~1' -TimeoutSec 3; if ($r.StatusCode -eq 200) { exit 0 } } catch {} ; Start-Sleep -Seconds 1 } while ((Get-Date) -lt $deadline); exit 1"
exit /b %errorlevel%

:missing_python
echo ERROR: Missing .venv\Scripts\python.exe. Set up the project environment before the offline demo.
goto fail
:missing_ui
echo ERROR: Missing corn_leaf_ui\app.py. Place DEMO.bat in the repository root.
goto fail
:missing_api
echo ERROR: Backend not found in the repository or sibling classification_leaf_corn_api worktree.
goto fail
:missing_models
echo ERROR: Missing local model checkpoints. Prepare all three .pt files before the demo.
goto fail
:busy_ports
echo ERROR: Port 8000 or 8501 may already be in use, or the port check failed.
echo Stop your existing API and Streamlit processes with Ctrl+C, then run DEMO.bat again.
goto fail
:startup_error
echo ERROR: A service did not become ready. Inspect the server windows.
echo Stop any running demo servers before retrying.
:fail
pause
exit /b 1
