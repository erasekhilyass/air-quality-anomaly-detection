@echo off
title Air Quality — Anomaly Detection Dashboard
color 0A

echo.
echo  ==========================================
echo   Air Quality ^| Anomaly Detection Demo
echo   LSTM Autoencoder ^| UCI Air Quality
echo  ==========================================
echo.

echo  [1/2] Installation des dependances...
echo.
python -m pip install streamlit matplotlib pandas numpy scikit-learn joblib --quiet

if %errorlevel% neq 0 (
    echo.
    echo  ERREUR : Python n'est pas installe ou introuvable.
    echo  Telecharge Python sur https://www.python.org/downloads/
    echo  Coche bien "Add Python to PATH" lors de l'installation.
    echo.
    pause
    exit /b 1
)

echo  [2/2] Lancement du dashboard...
echo.
echo  Ouverture dans le navigateur : http://localhost:8501
echo  Pour arreter : ferme cette fenetre ou appuie sur Ctrl+C
echo.

python -m streamlit run dashboard.py --server.port 8501 --browser.gatherUsageStats false

if %errorlevel% neq 0 (
    echo.
    echo  ERREUR : dashboard.py introuvable.
    echo  Assure-toi que dashboard.py est dans le meme dossier que ce fichier .bat
    echo.
    pause
)
