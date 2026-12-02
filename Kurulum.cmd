@echo off
setlocal
set "PPE_ROOT=%~dp0"
set "PPE_BASE=%~1"
set "PPE_WHEELHOUSE=%~2"
set "PPE_MAIN_ENV=%PPE_ROOT%.venv"
set "PPE_MEDIA_ROOT=%PPE_ROOT%outputs\eldiven_v3_veri\pilot_el_noktalari_20261130_01"
set "PPE_MEDIA_ENV=%PPE_MEDIA_ROOT%\.venv-mediapipe"
set "PPE_MAIN=%PPE_MAIN_ENV%\Scripts\python.exe"
set "PPE_MEDIA=%PPE_MEDIA_ENV%\Scripts\python.exe"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_NO_INPUT=1"

if not "%~3"=="" goto Usage
if defined PPE_WHEELHOUSE if not exist "%PPE_WHEELHOUSE%\." goto WheelhouseMissing
call :BasePython -B -c "import struct, sys; assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8, 'Python 3.12 x64 gerekli'"
if errorlevel 1 goto PythonMissing

if not exist "%PPE_MAIN%" (
    call :BasePython -m venv "%PPE_MAIN_ENV%"
    if errorlevel 1 goto Failed
)
if not exist "%PPE_MEDIA%" (
    call :BasePython -m venv "%PPE_MEDIA_ENV%"
    if errorlevel 1 goto Failed
)
if defined PPE_WHEELHOUSE goto LocalInstall

"%PPE_MAIN%" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 --no-deps "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
if errorlevel 1 goto Failed
"%PPE_MAIN%" -m pip install --only-binary=:all: -r "%PPE_ROOT%requirements-dev.txt"
if errorlevel 1 goto Failed
"%PPE_MEDIA%" -m pip install --only-binary=:all: -r "%PPE_MEDIA_ROOT%\requirements-mediapipe.txt"
if errorlevel 1 goto Failed
goto Check

:LocalInstall
"%PPE_MAIN%" -m pip install --only-binary=:all: --no-index --find-links "%PPE_WHEELHOUSE%" -r "%PPE_ROOT%requirements-dev.txt"
if errorlevel 1 goto Failed
"%PPE_MEDIA%" -m pip install --only-binary=:all: --no-index --find-links "%PPE_WHEELHOUSE%" -r "%PPE_MEDIA_ROOT%\requirements-mediapipe.txt"
if errorlevel 1 goto Failed

:Check
"%PPE_MAIN%" -m pip check
if errorlevel 1 goto Failed
"%PPE_MEDIA%" -m pip check
if errorlevel 1 goto Failed
echo Kurulum denetimi tamamlandi. Baslat.cmd --check-only ile modelleri dogrulayin.
exit /b 0

:BasePython
if defined PPE_BASE goto SelectedPython
py -3.12 %*
exit /b %errorlevel%

:SelectedPython
"%PPE_BASE%" %*
exit /b %errorlevel%

:Usage
echo Kullanim: Kurulum.cmd ["Python 3.12 x64 python.exe"] ["Yerel wheel klasoru"]
exit /b 2

:WheelhouseMissing
echo Yerel wheel klasoru bulunamadi.
exit /b 2

:PythonMissing
echo Python 3.12 x64 gerekli. Python yolunu Kurulum.cmd dosyasina ilk parametre olarak verin.
exit /b 1

:Failed
echo Kurulum tamamlanamadi. Yukaridaki hata satirini kontrol edin.
exit /b 1
