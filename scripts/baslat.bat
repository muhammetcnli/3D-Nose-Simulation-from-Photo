@echo off
rem Tek komutla baslat: eski sunucuyu kapatir, on yuzu derler, API + arayuzu http://localhost:8000 'de acar.
rem Kullanim (repo kokunden):  scripts\baslat.bat
chcp 65001 >nul
cd /d "%~dp0.."

echo [1/4] 8000 portundaki eski sunucu kapatiliyor...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000 " ^| findstr LISTENING') do (
  echo        PID %%p kapatiliyor
  taskkill /PID %%p /F >nul 2>&1
)

if not exist backend\.venv\Scripts\python.exe (
  echo HATA: backend\.venv yok. Once requirements.txt'deki kurulumu yapin.
  pause
  exit /b 1
)

echo [2/4] On yuz bagimliliklari kontrol ediliyor...
rem package.json'daki her paket kurulu mu? (npm ls eksik paket varsa hata kodu doner)
pushd frontend
call npm ls --depth=0 >nul 2>&1
if errorlevel 1 (
  echo        Eksik paket var, npm install calistiriliyor...
  call npm install
)
popd

echo [3/4] On yuz derleniyor...
pushd frontend
call npm run build
set BUILD_ERR=%errorlevel%
popd
if not "%BUILD_ERR%"=="0" (
  echo HATA: on yuz derlenemedi, yukaridaki mesaja bakin.
  pause
  exit /b 1
)

echo [4/4] Sunucu baslatiliyor. Tarayicida: http://localhost:8000
echo       Yesil "Sistem hazir" seridini bekleyin. Kapatmak icin: Ctrl+C
backend\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 0.0.0.0 --port 8000
pause
