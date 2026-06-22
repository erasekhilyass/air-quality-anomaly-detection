"""
=============================================================
  PROJET : Détection de pollution par Deep Learning
  ÉTAPE  : Jour 1-2 — Data Preparation
  Dataset: UCI Air Quality (Kaggle - fedesoriano)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# ÉTAPE 1 : Chargement du CSV
# ─────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Charge le fichier CSV UCI Air Quality.
    
    Notes importantes sur ce dataset :
      - Séparateur : point-virgule (;)
      - Décimales  : virgule (,) → à convertir
      - Valeurs manquantes encodées comme -200
      - Deux colonnes vides à la fin (artefact Excel)
    """
    print("=" * 60)
    print("ÉTAPE 1 : Chargement du dataset")
    print("=" * 60)

    df = pd.read_csv(
        filepath,
        sep=';',           # séparateur point-virgule
        decimal=',',       # décimales avec virgule (format européen)
        parse_dates=False, # on gère les dates manuellement après
        low_memory=False
    )

    # Supprimer les colonnes vides générées par Excel
    df.dropna(axis=1, how='all', inplace=True)
    df.dropna(axis=0, how='all', inplace=True)

    print(f"✓ Fichier chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print(f"\nColonnes disponibles :\n{list(df.columns)}\n")
    return df


# ─────────────────────────────────────────────────────────────
# ÉTAPE 2 : Parsing des dates et construction de l'index temporel
# ─────────────────────────────────────────────────────────────

def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fusionne les colonnes 'Date' et 'Time' en un seul index datetime.
    
    Format original : Date = DD/MM/YYYY, Time = HH.MM.SS
    Le point (.) dans l'heure est non-standard → on le remplace par ':'
    """
    print("=" * 60)
    print("ÉTAPE 2 : Parsing des dates")
    print("=" * 60)

    # Remplacer les points dans l'heure (ex: "18.00.00" → "18:00:00")
    df['Time'] = df['Time'].str.replace('.', ':', regex=False)

    # Fusionner Date + Time en une seule colonne datetime
    df['Datetime'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time'],
        format='%d/%m/%Y %H:%M:%S',
        errors='coerce'   # les lignes non parsables → NaT
    )

    # Supprimer les lignes avec datetime invalide
    before = len(df)
    df.dropna(subset=['Datetime'], inplace=True)
    after = len(df)
    if before - after > 0:
        print(f"  ⚠ {before - after} lignes avec dates invalides supprimées")

    # Définir Datetime comme index
    df.set_index('Datetime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)

    # Trier chronologiquement
    df.sort_index(inplace=True)

    print(f"✓ Index temporel créé")
    print(f"  Début : {df.index.min()}")
    print(f"  Fin   : {df.index.max()}")
    print(f"  Durée : {(df.index.max() - df.index.min()).days} jours\n")
    return df


# ─────────────────────────────────────────────────────────────
# ÉTAPE 3 : Remplacement des -200 par NaN
# ─────────────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Dans ce dataset, -200 est le code officiel pour 'valeur manquante'.
    
    Stratégie de nettoyage :
      1. Remplacer -200 par NaN
      2. Interpolation linéaire pour les gaps courts (≤ 3h)
      3. Forward/backward fill pour les gaps restants
      4. Supprimer les lignes encore incomplètes (rare)
    """
    print("=" * 60)
    print("ÉTAPE 3 : Gestion des valeurs manquantes (-200 → NaN)")
    print("=" * 60)

    # Compter les -200 avant nettoyage
    nb_missing = (df == -200).sum()
    print("\nValeurs -200 par colonne (avant nettoyage) :")
    print(nb_missing[nb_missing > 0].to_string())
    print(f"\nTotal : {(df == -200).sum().sum()} valeurs manquantes\n")

    # Remplacement -200 → NaN
    df.replace(-200, np.nan, inplace=True)

    # Interpolation linéaire (limite : 3 points consécutifs max)
    df.interpolate(method='linear', limit=3, inplace=True)

    # Remplissage forward puis backward pour les gaps plus longs
    df.fillna(method='ffill', limit=6, inplace=True)
    df.fillna(method='bfill', limit=6, inplace=True)

    # Supprimer les lignes encore incomplètes
    before = len(df)
    df.dropna(inplace=True)
    dropped = before - len(df)

    print(f"✓ Nettoyage terminé")
    print(f"  Stratégie : interpolation linéaire + ffill/bfill")
    print(f"  Lignes supprimées (irrécupérables) : {dropped}")
    print(f"  Dataset final : {len(df)} lignes\n")

    return df


# ─────────────────────────────────────────────────────────────
# ÉTAPE 4 : Sélection des features et calcul de l'AQI simplifié
# ─────────────────────────────────────────────────────────────

# Colonnes du dataset UCI Air Quality
FEATURE_COLS = [
    'PT08.S1(CO)',   # Capteur CO
    'PT08.S2(NMHC)', # Capteur hydrocarbures non-méthaniques
    'PT08.S3(NOx)',  # Capteur NOx
    'PT08.S4(NO2)',  # Capteur NO2
    'PT08.S5(O3)',   # Capteur O3
    'T',             # Température
    'RH',            # Humidité relative
    'AH',            # Humidité absolue
]

REFERENCE_COLS = [
    'CO(GT)',        # CO réel (mg/m³)
    'NOx(GT)',       # NOx réel (µg/m³)
    'NO2(GT)',       # NO2 réel (µg/m³)
    'C6H6(GT)',      # Benzène réel (µg/m³)
]


def compute_aqi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule un AQI simplifié basé sur CO, NO2, et Benzène.
    
    Formule simplifiée (basée sur les seuils EPA) :
      AQI_CO   : 0-50 → CO 0-4.4, 51-100 → 4.4-9.4 mg/m³
      AQI_NO2  : 0-50 → 0-53, 51-100 → 53-100 µg/m³
      AQI final = max des sous-indices
    
    Note : dans un projet complet, utiliser le vrai calcul EPA avec
    breakpoints officiels pour chaque polluant.
    """
    # Sous-indice CO (normalisé sur 0-500)
    co = df['CO(GT)'].clip(0, 50)
    aqi_co = (co / 50) * 500

    # Sous-indice NO2
    no2 = df['NO2(GT)'].clip(0, 2000)
    aqi_no2 = (no2 / 2000) * 500

    # Sous-indice Benzène
    benz = df['C6H6(GT)'].clip(0, 60)
    aqi_benz = (benz / 60) * 500

    # AQI = le pire des trois sous-indices
    df['AQI'] = np.maximum.reduce([aqi_co, aqi_no2, aqi_benz])
    df['AQI'] = df['AQI'].clip(0, 500).round(1)

    print(f"✓ AQI calculé")
    print(f"  Min : {df['AQI'].min():.1f}")
    print(f"  Max : {df['AQI'].max():.1f}")
    print(f"  Moyenne : {df['AQI'].mean():.1f}\n")

    return df


def add_alert_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute une colonne 'Alert' avec les niveaux OMS/EPA :
      0 = Bon (0-50)
      1 = Modéré (51-100)
      2 = Mauvais pour groupes sensibles (101-150)
      3 = Mauvais (151-200)
      4 = Très mauvais (201-300)
      5 = Dangereux (>300)
    """
    conditions = [
        df['AQI'] <= 50,
        (df['AQI'] > 50)  & (df['AQI'] <= 100),
        (df['AQI'] > 100) & (df['AQI'] <= 150),
        (df['AQI'] > 150) & (df['AQI'] <= 200),
        (df['AQI'] > 200) & (df['AQI'] <= 300),
        df['AQI'] > 300,
    ]
    labels = [0, 1, 2, 3, 4, 5]
    df['Alert'] = np.select(conditions, labels, default=0)

    dist = df['Alert'].value_counts().sort_index()
    label_names = {
        0: 'Bon', 1: 'Modéré', 2: 'Sensibles', 
        3: 'Mauvais', 4: 'Très mauvais', 5: 'Dangereux'
    }
    print("Distribution des niveaux d'alerte :")
    for lvl, count in dist.items():
        pct = count / len(df) * 100
        print(f"  {label_names[lvl]:15s} (niveau {lvl}) : {count:4d} heures ({pct:.1f}%)")
    print()

    return df


# ─────────────────────────────────────────────────────────────
# ÉTAPE 5 : Normalisation MinMax
# ─────────────────────────────────────────────────────────────

def normalize_features(df: pd.DataFrame, feature_cols: list):
    """
    Normalise les features entre 0 et 1 avec MinMaxScaler.
    
    IMPORTANT : on fit le scaler UNIQUEMENT sur le train set
    pour éviter le data leakage. Ici on retourne le scaler
    pour pouvoir dénormaliser les prédictions plus tard.
    
    Returns:
        df_scaled  : DataFrame avec features normalisées
        scaler     : scaler fitté (à sauvegarder avec joblib)
    """
    print("=" * 60)
    print("ÉTAPE 4 : Normalisation MinMax")
    print("=" * 60)

    # Garder seulement les colonnes disponibles
    available_cols = [c for c in feature_cols if c in df.columns]
    print(f"Features sélectionnées : {available_cols}\n")

    scaler = MinMaxScaler(feature_range=(0, 1))

    df_scaled = df.copy()
    df_scaled[available_cols] = scaler.fit_transform(df[available_cols])

    # Normaliser aussi l'AQI (target)
    aqi_scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled['AQI_scaled'] = aqi_scaler.fit_transform(df[['AQI']])

    print(f"✓ Normalisation appliquée sur {len(available_cols)} features")
    print(f"  Plage : [0.0, 1.0] pour toutes les colonnes\n")

    return df_scaled, scaler, aqi_scaler, available_cols


# ─────────────────────────────────────────────────────────────
# ÉTAPE 6 : Création des séquences temporelles (fenêtre glissante)
# ─────────────────────────────────────────────────────────────

def create_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    window_size: int = 24,   # 24h de contexte en entrée
    horizon: int = 6          # prédire les 6 prochaines heures
):
    """
    Transforme le DataFrame en séquences pour le LSTM.
    
    Principe de la fenêtre glissante :
    
    t=0                t=23 | t=24       t=29
    [──────────────────────]→[──────────]
          INPUT (24h)              OUTPUT (6h)
    
    t=1                t=24 | t=25       t=30
    [──────────────────────]→[──────────]
          INPUT (24h)              OUTPUT (6h)
    
    Chaque pas glisse d'1 heure → dataset très riche.
    
    Returns:
        X : array (n_samples, window_size, n_features)
        y : array (n_samples, horizon) — AQI futur
    """
    print("=" * 60)
    print("ÉTAPE 5 : Création des séquences temporelles")
    print("=" * 60)
    print(f"  Fenêtre d'entrée : {window_size}h")
    print(f"  Horizon prédit   : {horizon}h\n")

    # Garder seulement les colonnes disponibles
    available_cols = [c for c in feature_cols if c in df.columns]
    
    X_data = df[available_cols].values
    y_data = df['AQI_scaled'].values

    X_sequences = []
    y_sequences = []

    total = len(df) - window_size - horizon + 1

    for i in range(total):
        # Fenêtre d'entrée : 24 timesteps × n_features
        X_sequences.append(X_data[i : i + window_size])
        # Cible : AQI pour les 6 prochaines heures
        y_sequences.append(y_data[i + window_size : i + window_size + horizon])

    X = np.array(X_sequences, dtype=np.float32)
    y = np.array(y_sequences, dtype=np.float32)

    print(f"✓ Séquences créées")
    print(f"  X shape : {X.shape}  (samples, timesteps, features)")
    print(f"  y shape : {y.shape}  (samples, horizon)\n")

    return X, y


# ─────────────────────────────────────────────────────────────
# ÉTAPE 7 : Split train / validation / test (temporel !)
# ─────────────────────────────────────────────────────────────

def temporal_split(X: np.ndarray, y: np.ndarray, train_ratio=0.70, val_ratio=0.15):
    """
    Split TEMPOREL (pas aléatoire !) pour éviter le data leakage.
    
    On ne shuffle PAS les données : le passé prédit le futur.
    Si on faisait un split aléatoire, le modèle pourrait "voir"
    des données futures pendant l'entraînement → biais énorme.
    
    Répartition :
      ├── Train (70%) ────────────────────────────┤
                         ├── Val (15%) ──────────┤
                                        ├── Test (15%) ──┤
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end],       y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:],          y[val_end:]

    print("=" * 60)
    print("ÉTAPE 6 : Split train / val / test (temporel)")
    print("=" * 60)
    print(f"  Train : {X_train.shape[0]:5d} séquences  ({train_ratio*100:.0f}%)")
    print(f"  Val   : {X_val.shape[0]:5d} séquences  ({val_ratio*100:.0f}%)")
    print(f"  Test  : {X_test.shape[0]:5d} séquences  ({(1-train_ratio-val_ratio)*100:.0f}%)\n")

    return X_train, y_train, X_val, y_val, X_test, y_test


# ─────────────────────────────────────────────────────────────
# ÉTAPE 8 : Visualisations EDA
# ─────────────────────────────────────────────────────────────

def plot_eda(df: pd.DataFrame, save_path: str = None):
    """
    Génère 4 visualisations essentielles pour comprendre les données :
      1. Série temporelle de l'AQI sur toute la période
      2. Distribution des niveaux d'alerte
      3. Matrice de corrélation des polluants
      4. Profil horaire moyen (pattern intra-journalier)
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('UCI Air Quality — Analyse Exploratoire (EDA)', fontsize=14, fontweight='bold')
    colors = {'Bon': '#22c55e', 'Modéré': '#eab308', 'Mauvais': '#f97316',
              'Très mauvais': '#ef4444', 'Dangereux': '#a855f7'}

    # ── 1. Série temporelle AQI ──────────────────────────────
    ax1 = axes[0, 0]
    ax1.plot(df.index, df['AQI'], linewidth=0.6, color='#3b82f6', alpha=0.8)
    ax1.axhline(50,  color='#22c55e', linestyle='--', linewidth=0.8, label='Bon (50)')
    ax1.axhline(100, color='#eab308', linestyle='--', linewidth=0.8, label='Modéré (100)')
    ax1.axhline(150, color='#f97316', linestyle='--', linewidth=0.8, label='Mauvais (150)')
    ax1.set_title('Évolution de l\'AQI', fontsize=11)
    ax1.set_ylabel('AQI')
    ax1.legend(fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)

    # ── 2. Distribution des alertes ──────────────────────────
    ax2 = axes[0, 1]
    label_map = {0: 'Bon', 1: 'Modéré', 2: 'Sensibles',
                 3: 'Mauvais', 4: 'Très mauvais', 5: 'Dangereux'}
    color_map  = {0: '#22c55e', 1: '#eab308', 2: '#f97316',
                  3: '#ef4444', 4: '#dc2626', 5: '#a855f7'}
    dist = df['Alert'].value_counts().sort_index()
    bars = ax2.bar(
        [label_map[i] for i in dist.index],
        dist.values,
        color=[color_map[i] for i in dist.index],
        edgecolor='white', linewidth=0.5
    )
    for bar, val in zip(bars, dist.values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 str(val), ha='center', va='bottom', fontsize=9)
    ax2.set_title('Distribution des niveaux d\'alerte', fontsize=11)
    ax2.set_ylabel('Nombre d\'heures')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=20)

    # ── 3. Matrice de corrélation ────────────────────────────
    ax3 = axes[1, 0]
    poll_cols = [c for c in ['CO(GT)', 'NOx(GT)', 'NO2(GT)', 'C6H6(GT)', 'T', 'RH'] if c in df.columns]
    if poll_cols:
        corr = df[poll_cols + ['AQI']].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, ax=ax3, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, square=True, linewidths=0.3,
            cbar_kws={'shrink': 0.7}, annot_kws={'size': 8}
        )
    ax3.set_title('Corrélations entre polluants', fontsize=11)

    # ── 4. Profil horaire moyen ──────────────────────────────
    ax4 = axes[1, 1]
    hourly = df.groupby(df.index.hour)['AQI'].mean()
    ax4.fill_between(hourly.index, hourly.values, alpha=0.2, color='#6366f1')
    ax4.plot(hourly.index, hourly.values, color='#6366f1', linewidth=2, marker='o', markersize=4)
    ax4.axvspan(7, 9,   alpha=0.1, color='red',    label='Rush matin')
    ax4.axvspan(17, 19, alpha=0.1, color='orange', label='Rush soir')
    ax4.set_xticks(range(0, 24))
    ax4.set_title('Profil AQI moyen par heure de la journée', fontsize=11)
    ax4.set_xlabel('Heure')
    ax4.set_ylabel('AQI moyen')
    ax4.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Graphique EDA sauvegardé : {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────

def run_pipeline(filepath: str):
    """
    Lance toutes les étapes de préparation des données.
    
    Usage :
        X_train, y_train, X_val, y_val, X_test, y_test, scalers = run_pipeline('AirQualityUCI.csv')
    """
    print("\n" + "=" * 60)
    print("  PIPELINE DATA PREPARATION — AIR QUALITY DL")
    print("=" * 60 + "\n")

    # 1. Chargement
    df = load_data(filepath)

    # 2. Dates
    df = parse_datetime(df)

    # 3. Valeurs manquantes
    df = handle_missing_values(df)

    # 4. AQI + labels
    print("=" * 60)
    print("ÉTAPE 4 : Calcul AQI et labels d'alerte")
    print("=" * 60 + "\n")
    df = compute_aqi(df)
    df = add_alert_label(df)

    # 5. EDA (optionnel, commenter en production)
    print("=" * 60)
    print("Génération des visualisations EDA...")
    print("=" * 60)
    try:
        plot_eda(df, save_path='eda_air_quality.png')
    except Exception as e:
        print(f"  (Visualisation ignorée : {e})")

    # 6. Normalisation
    all_features = FEATURE_COLS + REFERENCE_COLS
    df_scaled, scaler, aqi_scaler, feature_cols = normalize_features(df, all_features)

    # 7. Séquences
    X, y = create_sequences(df_scaled, feature_cols, window_size=24, horizon=6)

    # 8. Split
    X_train, y_train, X_val, y_val, X_test, y_test = temporal_split(X, y)

    # ── Sauvegarde ──────────────────────────────────────────
    print("=" * 60)
    print("Sauvegarde des données préparées")
    print("=" * 60)
    np.save('X_train.npy', X_train)
    np.save('y_train.npy', y_train)
    np.save('X_val.npy',   X_val)
    np.save('y_val.npy',   y_val)
    np.save('X_test.npy',  X_test)
    np.save('y_test.npy',  y_test)
    df.to_csv('air_quality_cleaned.csv')

    # Sauvegarder les scalers pour dénormalisation plus tard
    import joblib
    joblib.dump(scaler,     'feature_scaler.pkl')
    joblib.dump(aqi_scaler, 'aqi_scaler.pkl')

    print("✓ Fichiers sauvegardés :")
    print("  X_train.npy / y_train.npy")
    print("  X_val.npy   / y_val.npy")
    print("  X_test.npy  / y_test.npy")
    print("  air_quality_cleaned.csv")
    print("  feature_scaler.pkl / aqi_scaler.pkl")

    print("\n" + "=" * 60)
    print("  ✅ DATA PREP TERMINÉE — Prêt pour le Jour 3 (LSTM)")
    print("=" * 60)

    scalers = {'features': scaler, 'aqi': aqi_scaler}
    return X_train, y_train, X_val, y_val, X_test, y_test, scalers, df


# ─────────────────────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # ⚠️ Remplacer par le chemin réel vers ton fichier CSV
    CSV_PATH = 'AirQualityUCI.csv'

    results = run_pipeline(CSV_PATH)
    X_train, y_train, X_val, y_val, X_test, y_test, scalers, df_clean = results

    # Récap final
    print(f"\nRécapitulatif des tenseurs prêts pour le LSTM :")
    print(f"  X_train : {X_train.shape}")
    print(f"  X_val   : {X_val.shape}")
    print(f"  X_test  : {X_test.shape}")
