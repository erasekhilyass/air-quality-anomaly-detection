# =============================================================
#  COLAB — Détection d'anomalies Air Quality
#  Copie chaque bloc dans une cellule séparée
# =============================================================

# ── CELLULE 1 : Upload du CSV ────────────────────────────────
from google.colab import files
print("📂 Upload AirQualityUCI.csv")
files.upload()

# ── CELLULE 2 : Dépendances ──────────────────────────────────
!pip install scikit-learn joblib tensorflow -q
print("✓ Dépendances installées")

# ── CELLULE 3 : Upload et lancement anomaly_detector.py ─────
from google.colab import files
print("📂 Upload anomaly_detector.py")
files.upload()

exec(open('anomaly_detector.py').read())
autoencoder, results, threshold, history = run_anomaly_detection('AirQualityUCI.csv')

# ── CELLULE 4 : Voir les anomalies détectées ─────────────────
import pandas as pd
results = pd.read_csv('anomalies_detected.csv', index_col=0, parse_dates=True)

print("=== Résumé ===")
print(results['severity'].value_counts())

print("\n=== TOP 10 Événements Extrêmes ===")
extremes = results[results['severity'] == 'EXTRÊME'].sort_values('error', ascending=False)
print(extremes.head(10))

# ── CELLULE 5 : Télécharger les résultats ────────────────────
from google.colab import files
files.download('anomaly_detection_results.png')
files.download('anomalies_detected.csv')
files.download('autoencoder_final.keras')
print("✓ Fichiers téléchargés !")
