@echo off
cd /d "%~dp0"
echo === Classification de la retinopathie diabetique ===
if not exist models\model.keras (
  echo Le modele models\model.keras est introuvable. Telechargez-le depuis la release GitHub.
  pause
  exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Desktop n'est pas demarre. Ouvre Docker Desktop puis relance ce fichier.
  pause
  exit /b 1
)
echo Demarrage... Le premier lancement telecharge TensorFlow (plusieurs minutes).
docker compose up -d --build
if errorlevel 1 (
  pause
  exit /b 1
)
:wait
powershell -NoProfile -Command "try { Invoke-WebRequest http://localhost:8501 -UseBasicParsing -TimeoutSec 3 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  timeout /t 3 >nul
  goto wait
)
start http://localhost:8501
echo Demo ouverte : http://localhost:8501  (API : http://localhost:8000/docs)
pause
