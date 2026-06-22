"""
=============================================================
  DEMO MAROC — Données réelles de qualité de l'air
  Source : OpenAQ (données publiques gratuites)
  Usage  : python morocco_demo.py
=============================================================
"""

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ── CONFIGURATION ────────────────────────────────────────────
CITIES = {
    "Casablanca": {"lat": 33.5731, "lon": -7.5898},
    "Rabat":      {"lat": 34.0209, "lon": -6.8416},
    "Marrakech":  {"lat": 31.6295, "lon": -7.9811},
}

CITY = "Casablanca"  # Changer ici pour une autre ville


# ── ÉTAPE 1 : Télécharger les données depuis OpenAQ ──────────

def fetch_morocco_data(city_name, lat, lon, limit=1000):
    """
    Récupère les mesures de qualité de l'air depuis OpenAQ API v3
    pour une ville marocaine donnée.
    """
    print(f"\n{'='*60}")
    print(f"  DEMO MAROC — {city_name}")
    print(f"  Source : OpenAQ API (données publiques)")
    print(f"{'='*60}\n")

    print(f"  Recherche des stations autour de {city_name}...")

    # Chercher les locations disponibles
    url_locations = "https://api.openaq.org/v3/locations"
    params = {
        "coordinates": f"{lat},{lon}",
        "radius": 50000,  # 50km autour de la ville
        "limit": 10,
    }

    try:
        resp = requests.get(url_locations, params=params, timeout=10)
        data = resp.json()
        locations = data.get("results", [])

        if not locations:
            print(f"  ⚠ Aucune station trouvée près de {city_name}")
            print(f"  → Utilisation des données simulées réalistes\n")
            return generate_realistic_morocco_data(city_name)

        print(f"  ✓ {len(locations)} station(s) trouvée(s)")
        for loc in locations[:3]:
            print(f"    - {loc.get('name', 'N/A')} (id: {loc.get('id', 'N/A')})")

        # Prendre la première station
        station_id = locations[0]['id']
        station_name = locations[0].get('name', 'Station inconnue')
        print(f"\n  Station sélectionnée : {station_name}")

        # Récupérer les mesures
        url_measurements = f"https://api.openaq.org/v3/locations/{station_id}/measurements"
        params_m = {
            "limit": limit,
            "order_by": "datetime",
            "sort_order": "desc",
        }

        resp_m = requests.get(url_measurements, params=params_m, timeout=15)
        measurements = resp_m.json().get("results", [])

        if not measurements:
            print("  ⚠ Pas de mesures disponibles → données simulées")
            return generate_realistic_morocco_data(city_name)

        print(f"  ✓ {len(measurements)} mesures téléchargées")

        # Construire le DataFrame
        records = []
        for m in measurements:
            records.append({
                'datetime': m.get('period', {}).get('datetimeFrom', {}).get('utc', ''),
                'parameter': m.get('parameter', {}).get('name', ''),
                'value': m.get('value', np.nan),
                'unit': m.get('parameter', {}).get('units', ''),
            })

        df = pd.DataFrame(records)
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        df = df.dropna(subset=['datetime'])
        df = df.pivot_table(
            index='datetime', columns='parameter',
            values='value', aggfunc='mean'
        ).reset_index()

        print(f"  Paramètres disponibles : {list(df.columns)}")
        return df, station_name

    except Exception as e:
        print(f"  ⚠ Erreur API : {e}")
        print(f"  → Utilisation des données simulées réalistes\n")
        return generate_realistic_morocco_data(city_name)


def generate_realistic_morocco_data(city_name):
    """
    Génère des données réalistes de pollution pour une ville marocaine.
    Basé sur les valeurs typiques mesurées au Maroc (ABHBC, OMS).
    Casablanca : pollution modérée-élevée due au trafic dense.
    """
    print(f"  Génération de données réalistes pour {city_name}...")
    print(f"  (Basé sur les mesures typiques marocaines - ABHBC)\n")

    np.random.seed(42)
    n_hours = 168  # 1 semaine de données horaires

    # Profil horaire typique Casablanca (rush 7h-9h et 17h-19h)
    hours = np.arange(n_hours) % 24
    rush_morning = np.exp(-0.5 * ((hours - 8) / 1.5) ** 2)
    rush_evening = np.exp(-0.5 * ((hours - 18) / 1.5) ** 2)
    daily_pattern = 0.4 + 0.6 * (rush_morning + rush_evening)

    # CO typique Casablanca : 1.5-4.5 mg/m³ (élevé vs norme OMS 4mg/m³)
    co_base = 2.5
    co = co_base * daily_pattern + np.random.normal(0, 0.3, n_hours)
    co = np.clip(co, 0.5, 8.0)

    # Ajouter un événement extrême (embouteillage intense / incendie)
    # Jour 3, heure 14h-18h
    event_start = 3 * 24 + 14
    event_end = 3 * 24 + 18
    co[event_start:event_end] *= 3.5  # pic × 3.5

    # NO2 typique : 40-80 µg/m³
    no2_base = 55
    no2 = no2_base * daily_pattern + np.random.normal(0, 8, n_hours)
    no2 = np.clip(no2, 10, 200)
    no2[event_start:event_end] *= 2.8

    # Température Casablanca : 15-28°C selon saison
    temp_base = 22
    temp = temp_base + 5 * np.sin(2 * np.pi * hours / 24) + \
           np.random.normal(0, 1, n_hours)

    # Humidité : 50-75% (influence de l'Atlantique)
    humidity = 65 + 10 * np.sin(2 * np.pi * hours / 24 + np.pi) + \
               np.random.normal(0, 3, n_hours)
    humidity = np.clip(humidity, 30, 95)

    # Créer timestamps
    start = datetime.now() - timedelta(hours=n_hours)
    timestamps = [start + timedelta(hours=i) for i in range(n_hours)]

    df = pd.DataFrame({
        'Datetime': timestamps,
        'CO(GT)':   np.round(co, 3),
        'NO2(GT)':  np.round(no2, 1),
        'T':        np.round(temp, 1),
        'RH':       np.round(humidity, 1),
    })

    df.set_index('Datetime', inplace=True)

    print(f"  ✓ {len(df)} heures de données générées")
    print(f"  Période : {df.index[0].strftime('%d/%m/%Y %H:%M')} "
          f"→ {df.index[-1].strftime('%d/%m/%Y %H:%M')}")
    print(f"  CO moyen : {df['CO(GT)'].mean():.2f} mg/m³")
    print(f"  NO2 moyen : {df['NO2(GT)'].mean():.1f} µg/m³")
    print(f"  Événement simulé : "
          f"{df.index[event_start].strftime('%d/%m %H:%M')} "
          f"→ {df.index[event_end].strftime('%d/%m %H:%M')}\n")

    return df, f"Données réalistes {city_name} (ABHBC)"


# ── ÉTAPE 2 : Préparer les données pour le modèle ────────────

def prepare_for_model(df, window_size=24):
    """
    Prépare les données marocaines pour le LSTM Autoencoder.
    Normalise et crée les séquences de 24h.
    """
    print("="*60)
    print("  PRÉPARATION DES DONNÉES")
    print("="*60)

    # Garder uniquement les colonnes numériques disponibles
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"  Colonnes disponibles : {num_cols}")

    if len(num_cols) == 0:
        print("  ❌ Aucune colonne numérique trouvée")
        return None, None, None

    df_clean = df[num_cols].copy()
    df_clean = df_clean.replace(-200, np.nan)
    df_clean = df_clean.interpolate(method='linear', limit=3)
    df_clean = df_clean.ffill().bfill()
    df_clean = df_clean.dropna()

    print(f"  ✓ {len(df_clean)} lignes nettoyées")

    # Charger le scaler ou en créer un nouveau
    if os.path.exists('anomaly_scaler.pkl'):
        print("  ✓ Scaler UCI chargé (anomaly_scaler.pkl)")
        scaler = joblib.load('anomaly_scaler.pkl')

        # Adapter les colonnes au scaler UCI (12 features)
        uci_features = [
            'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)',
            'PT08.S2(NMHC)', 'NOx(GT)', 'PT08.S3(NOx)',
            'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH'
        ]

        # Créer un DataFrame avec les 12 features UCI, remplir les manquantes
        df_uci = pd.DataFrame(0.0, index=df_clean.index, columns=uci_features)
        for col in num_cols:
            if col in uci_features:
                df_uci[col] = df_clean[col].values
            elif col == 'NO2(GT)' and 'NO2' in col:
                df_uci['NO2(GT)'] = df_clean[col].values

        # Remplir T et RH si disponibles
        if 'T' in num_cols:
            df_uci['T'] = df_clean['T'].values
        if 'RH' in num_cols:
            df_uci['RH'] = df_clean['RH'].values

        data_scaled = scaler.transform(df_uci.values)
        n_features = 12

    else:
        print("  ⚠ Scaler UCI non trouvé → normalisation locale")
        from sklearn.preprocessing import MinMaxScaler
        scaler_local = MinMaxScaler()
        data_scaled = scaler_local.fit_transform(df_clean.values)
        n_features = data_scaled.shape[1]

    # Créer les séquences
    if len(data_scaled) < window_size:
        print(f"  ❌ Pas assez de données ({len(data_scaled)} < {window_size})")
        return None, None, None

    sequences = []
    timestamps = []
    for i in range(len(data_scaled) - window_size + 1):
        sequences.append(data_scaled[i:i + window_size])
        timestamps.append(df_clean.index[i + window_size - 1])

    X = np.array(sequences, dtype=np.float32)
    print(f"  ✓ {len(X)} séquences créées (shape: {X.shape})")

    return X, pd.DatetimeIndex(timestamps), n_features


# ── ÉTAPE 3 : Détection des anomalies ────────────────────────

def detect_anomalies(X, timestamps, city_name):
    """
    Charge le modèle entraîné sur UCI et détecte les anomalies
    dans les données marocaines.
    """
    print("\n" + "="*60)
    print("  DÉTECTION DES ANOMALIES")
    print("="*60)

    # Charger le modèle et le seuil
    if not os.path.exists('autoencoder_final.keras'):
        print("  ❌ Modèle non trouvé (autoencoder_final.keras)")
        print("  → Lance d'abord anomaly_detector.py sur Colab")
        return None

    from tensorflow.keras.models import load_model

    print("  Chargement du modèle LSTM Autoencoder...")
    model = load_model('autoencoder_final.keras', compile=False)
    print("  ✓ Modèle chargé")

    # Charger le seuil UCI
    if os.path.exists('threshold.npy'):
        threshold = float(np.load('threshold.npy')[0])
        print(f"  ✓ Seuil UCI chargé : {threshold:.4f}")
    else:
        threshold = 0.2053  # Seuil calculé sur UCI
        print(f"  ✓ Seuil par défaut : {threshold:.4f}")

    # Adapter la shape si nécessaire
    model_input_shape = model.input_shape
    expected_features = model_input_shape[-1]

    if X.shape[-1] != expected_features:
        # Padder ou tronquer
        if X.shape[-1] < expected_features:
            pad = np.zeros((X.shape[0], X.shape[1],
                           expected_features - X.shape[-1]))
            X = np.concatenate([X, pad], axis=-1)
        else:
            X = X[:, :, :expected_features]
        print(f"  ✓ Shape adaptée : {X.shape}")

    # Reconstruction et calcul d'erreur
    print(f"  Reconstruction de {len(X)} séquences...")
    X_pred = model.predict(X, verbose=0)
    errors = np.mean(np.abs(X - X_pred), axis=(1, 2))

    # Classification
    severity = np.where(
        errors > 2 * threshold, 'EXTRÊME',
        np.where(errors > threshold, 'ANOMALIE', 'NORMAL')
    )

    results = pd.DataFrame({
        'timestamp': timestamps,
        'error': errors,
        'severity': severity
    }).set_index('timestamp')

    # Stats
    n_total   = len(results)
    n_normal  = (results['severity'] == 'NORMAL').sum()
    n_anomaly = (results['severity'] == 'ANOMALIE').sum()
    n_extreme = (results['severity'] == 'EXTRÊME').sum()

    print(f"\n  RÉSULTATS — {city_name}")
    print(f"  {'─'*40}")
    print(f"  Total séquences : {n_total}")
    print(f"  ✅ NORMAL   : {n_normal}  ({n_normal/n_total*100:.1f}%)")
    print(f"  ⚠️  ANOMALIE : {n_anomaly}  ({n_anomaly/n_total*100:.1f}%)")
    print(f"  🚨 EXTRÊME  : {n_extreme}  ({n_extreme/n_total*100:.1f}%)")

    if n_extreme > 0:
        worst = results[results['severity'] == 'EXTRÊME'].sort_values(
            'error', ascending=False
        ).head(3)
        print(f"\n  Top événements extrêmes :")
        for ts, row in worst.iterrows():
            print(f"    🚨 {ts.strftime('%d/%m/%Y %H:%M')} — "
                  f"erreur={row['error']:.4f}")

    return results, threshold, errors


# ── ÉTAPE 4 : Visualisation ───────────────────────────────────

def plot_results(results, threshold, df_raw, city_name):
    """Graphique des anomalies détectées pour la ville marocaine."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(
        f'Détection d\'anomalies — {city_name} (Données réalistes)',
        fontsize=13, fontweight='bold'
    )

    # 1. Série temporelle CO
    ax1 = axes[0, 0]
    if 'CO(GT)' in df_raw.columns:
        ax1.plot(df_raw.index, df_raw['CO(GT)'],
                 color='#3b82f6', linewidth=1)
        ax1.set_title('Évolution CO(GT)', fontsize=11)
        ax1.set_ylabel('mg/m³')
        ax1.axhline(4.0, color='red', linestyle='--',
                    linewidth=1, label='Seuil OMS (4 mg/m³)')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)

    # 2. Erreur de reconstruction
    ax2 = axes[0, 1]
    normal_m  = results['severity'] == 'NORMAL'
    anomaly_m = results['severity'] == 'ANOMALIE'
    extreme_m = results['severity'] == 'EXTRÊME'

    ax2.plot(results.index, results['error'],
             color='#94a3b8', linewidth=0.8, alpha=0.7)
    if anomaly_m.any():
        ax2.scatter(results.index[anomaly_m],
                    results['error'][anomaly_m],
                    color='#f97316', s=15, zorder=3,
                    label=f'Anomalie ({anomaly_m.sum()})')
    if extreme_m.any():
        ax2.scatter(results.index[extreme_m],
                    results['error'][extreme_m],
                    color='#ef4444', s=40, zorder=4,
                    marker='*',
                    label=f'Extrême ({extreme_m.sum()})')
    ax2.axhline(threshold, color='#7c3aed', linewidth=1.5,
                linestyle='--', label=f'Seuil ({threshold:.4f})')
    ax2.axhline(threshold * 2, color='#ef4444', linewidth=1,
                linestyle=':', alpha=0.7, label='Seuil × 2')
    ax2.set_title('Erreur de reconstruction', fontsize=11)
    ax2.set_ylabel('Erreur MAE')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # 3. Répartition
    ax3 = axes[1, 0]
    counts = results['severity'].value_counts()
    colors_map = {
        'NORMAL': '#22c55e',
        'ANOMALIE': '#f97316',
        'EXTRÊME': '#ef4444'
    }
    pie_colors = [colors_map.get(k, 'gray') for k in counts.index]
    ax3.pie(counts.values, labels=counts.index,
            colors=pie_colors, autopct='%1.1f%%',
            startangle=90,
            wedgeprops=dict(edgecolor='white', linewidth=2))
    ax3.set_title('Répartition des séquences', fontsize=11)

    # 4. NO2 si disponible
    ax4 = axes[1, 1]
    if 'NO2(GT)' in df_raw.columns:
        ax4.plot(df_raw.index, df_raw['NO2(GT)'],
                 color='#8b5cf6', linewidth=1)
        ax4.axhline(40, color='red', linestyle='--',
                    linewidth=1, label='Seuil OMS NO2 (40 µg/m³)')
        ax4.set_title('Évolution NO2(GT)', fontsize=11)
        ax4.set_ylabel('µg/m³')
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'NO2 non disponible',
                 ha='center', va='center',
                 transform=ax4.transAxes, fontsize=12)

    plt.tight_layout()
    output_file = f'morocco_{city_name.lower()}_results.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n  ✓ Graphique sauvegardé : {output_file}")
    plt.show()


# ── PIPELINE PRINCIPAL ────────────────────────────────────────

if __name__ == '__main__':
    city = CITY
    lat  = CITIES[city]["lat"]
    lon  = CITIES[city]["lon"]

    # 1. Données
    result = fetch_morocco_data(city, lat, lon)
    if isinstance(result, tuple):
        df_raw, station_name = result
    else:
        df_raw, station_name = result, city

    # 2. Préparer
    X, timestamps, n_features = prepare_for_model(df_raw)

    if X is not None:
        # 3. Détecter
        detection = detect_anomalies(X, timestamps, city)

        if detection is not None:
            results, threshold, errors = detection

            # 4. Visualiser
            plot_results(results, threshold, df_raw, city)

            # 5. Sauvegarder
            results.to_csv(f'morocco_{city.lower()}_anomalies.csv')
            print(f"\n  ✓ Résultats sauvegardés : "
                  f"morocco_{city.lower()}_anomalies.csv")

    print("\n" + "="*60)
    print(f"  ✅ DEMO MAROC TERMINÉE — {city}")
    print("="*60)
