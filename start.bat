@echo off
rem Start Flask (backend) and React (frontend), then open the browser.
cd /d "%~dp0"
start "Flask 5000" cmd /k "cd /d backend && call .venv\Scripts\activate.bat && python app\main.py"
start "React 5173" cmd /k "cd /d frontend && (if not exist node_modules\react-router-dom npm install react-router-dom) && npm run dev"
timeout /t 10 /nobreak >nul
start "" http://localhost:5173
