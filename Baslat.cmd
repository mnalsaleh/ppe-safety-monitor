@echo off
setlocal
set "PPE_ROOT=%~dp0"
set "PPE_PYTHON=%PPE_ROOT%.venv\Scripts\python.exe"
set "YOLO_OFFLINE=true"
set "YOLO_CONFIG_DIR=%PPE_ROOT%outputs\ultralytics_config"
set "PYTHONUTF8=1"

if not exist "%PPE_PYTHON%" (
    echo Once Kurulum.cmd dosyasini calistirin.
    exit /b 1
)

"%PPE_PYTHON%" -B "%PPE_ROOT%scripts\stage4_webcam_wear_status.py" --model "%PPE_ROOT%outputs\core_final_runs\core_v10_final_candidate_20261031_160809_311374\weights\best.pt" --goggles-model "%PPE_ROOT%models\koruyucu_gozluk_v6.pt" --glove-preview --event-db "%PPE_ROOT%outputs\ppe_events.sqlite3" --capture-dir "%PPE_ROOT%outputs\stage4_preview_checks" %*
exit /b %errorlevel%
