# =============================================================
#  NOTEBOOK COLAB COMPLET
#  Colle chaque bloc dans une cellule séparée et exécute
#  dans l'ordre de haut en bas.
# =============================================================


# ─────────────────────────────────────────────────────────────
# CELLULE 1 — Upload du CSV
# ─────────────────────────────────────────────────────────────
from google.colab import files
uploaded = files.upload()
# → Sélectionne AirQualityUCI.csv depuis ton PC


# ─────────────────────────────────────────────────────────────
# CELLULE 2 — Installations
# ─────────────────────────────────────────────────────────────
!pip install scikit-learn joblib -q


# ─────────────────────────────────────────────────────────────
# CELLULE 3 — Upload + exécution data_preparation.py
# ─────────────────────────────────────────────────────────────
from google.colab import files
print("Upload data_preparation.py")
files.upload()

exec(open('data_preparation.py').read())
X_train, y_train, X_val, y_val, X_test, y_test, scalers, df_clean = run_pipeline('AirQualityUCI.csv')


# ─────────────────────────────────────────────────────────────
# CELLULE 4 — Upload + exécution lstm_model.py
# ─────────────────────────────────────────────────────────────
from google.colab import files
print("Upload lstm_model.py")
files.upload()

exec(open('lstm_model.py').read())
model, history, metrics = run_training_pipeline()


# ─────────────────────────────────────────────────────────────
# CELLULE 5 — Télécharger le modèle entraîné
# ─────────────────────────────────────────────────────────────
from google.colab import files
files.download('best_model.keras')
files.download('training_history.png')
files.download('predictions_vs_real.png')
