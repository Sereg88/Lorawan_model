@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist "runtime\python.exe" (
  echo Сначала распакуйте весь ZIP-архив в отдельную папку.
  pause
  exit /b 1
)
set "MPLBACKEND=Agg"
if not defined STREAMLIT_SERVER_HEADLESS set "STREAMLIT_SERVER_HEADLESS=false"
echo Модель LoRaWAN. Оставьте это окно открытым во время работы.
".\runtime\python.exe" -B ".\runtime\prepare.py"
if errorlevel 1 (
  echo Не удалось подготовить библиотеки. Проверьте свободное место и права на запись в папку.
  pause
  exit /b 1
)
echo Запускаю сервер. В браузере сначала появятся пять показателей, затем графики.
".\runtime\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false --server.showEmailPrompt=false --server.fileWatcherType=none
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
