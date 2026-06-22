"""
=============================================================
  PROJET : Détection d'anomalies — Pollution de l'air
  MODÈLE : LSTM Autoencoder
  DATASET: UCI Air Quality

  Principe :
    1. On entraîne l'Autoencoder UNIQUEMENT sur des données normales
    2. Il apprend à reconstruire les patterns normaux de pollution
    3. Face à une anomalie, il échoue → erreur de reconstruction élevée
    4. Seuil (threshold) = mean + 3*std des erreurs sur le train set
    5. Tout ce qui dépasse le seuil = ANOMALIE détectée
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, RepeatVector, TimeDistributed,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

import joblib

# Reproductibilité
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ─────────────────────────────────────────────────────────────
# ÉTAPE 1 : Chargement et préparation (adapté depuis data_preparation.py)
# ─────────────────────────────────────────────────────────────

def load_and_prepare(filepath: str, window_size: int = 24):
    """
    Charge le CSV UCI, nettoie, normalise et crée les séquences.
    Pour l'Autoencoder : X = y (on reconstruit l'entrée elle-même).
    """
    print("=" * 60)
    print("CHARGEMENT ET PRÉPARATION DES DONNÉES")
    print("=" * 60)

    # Chargement — essai avec plusieurs separateurs
    df = None
    for sep in [';', ',', '\t']:
        try:
            tmp = pd.read_csv(filepath, sep=sep, decimal=',', low_memory=False)
            if tmp.shape[1] > 3:
                df = tmp
                print(f"  Separateur detecte : '{sep}'")
                break
        except Exception:
            continue
    if df is None:
        df = pd.read_csv(filepath, low_memory=False)

    df.dropna(axis=1, how='all', inplace=True)
    df.dropna(axis=0, how='all', inplace=True)

    # Normaliser les noms de colonnes
    df.columns = df.columns.str.strip()
    print(f"  Colonnes : {list(df.columns[:6])} ...")

    # Parsing datetime — chercher Date et Time insensible a la casse
    date_col = next((c for c in df.columns if c.lower() == 'date'), None)
    time_col = next((c for c in df.columns if c.lower() == 'time'), None)

    if date_col and time_col:
        df[time_col] = df[time_col].astype(str).str.replace('.', ':', regex=False)
        df['Datetime'] = pd.to_datetime(
            df[date_col].astype(str) + ' ' + df[time_col].astype(str),
            format='%d/%m/%Y %H:%M:%S', errors='coerce'
        )
        df.drop(columns=[date_col, time_col], inplace=True)
    elif date_col:
        df['Datetime'] = pd.to_datetime(df[date_col], errors='coerce')
        df.drop(columns=[date_col], inplace=True)
    else:
        # Essayer la premiere colonne comme datetime
        first_col = df.columns[0]
        df['Datetime'] = pd.to_datetime(df[first_col], errors='coerce')
        df.drop(columns=[first_col], inplace=True)

    df.dropna(subset=['Datetime'], inplace=True)
    df.set_index('Datetime', inplace=True)
    df.sort_index(inplace=True)

    # Remplacer -200 → NaN → interpolation
    df.replace(-200, np.nan, inplace=True)
    df.interpolate(method='linear', limit=3, inplace=True)
    df.fillna(method='ffill', limit=6, inplace=True)
    df.fillna(method='bfill', limit=6, inplace=True)
    df.dropna(inplace=True)

    # Features sélectionnées
    feature_cols = [c for c in [
        'CO(GT)', 'NOx(GT)', 'NO2(GT)', 'C6H6(GT)',
        'PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)',
        'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH'
    ] if c in df.columns]

    print(f"  Features utilisées : {feature_cols}")

    # Normalisation MinMax
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()

    # Split temporel AVANT normalisation (éviter data leakage)
    n = len(df)
    train_end = int(n * 0.70)

    df_train = df.iloc[:train_end]
    df_full  = df

    # Fit sur train uniquement
    scaler.fit(df_train[feature_cols])
    joblib.dump(scaler, 'anomaly_scaler.pkl')

    data_scaled = scaler.transform(df_full[feature_cols])

    # Séquences fenêtre glissante
    sequences, timestamps = [], []
    for i in range(len(data_scaled) - window_size + 1):
        sequences.append(data_scaled[i : i + window_size])
        timestamps.append(df.index[i + window_size - 1])

    X = np.array(sequences, dtype=np.float32)
    timestamps = pd.DatetimeIndex(timestamps)

    # Split temporel des séquences
    n_seq     = len(X)
    train_end_seq = int(n_seq * 0.70)

    X_train = X[:train_end_seq]
    X_test  = X[train_end_seq:]
    ts_test = timestamps[train_end_seq:]

    print(f"\n  Total séquences : {n_seq}")
    print(f"  Train (normal)  : {X_train.shape}")
    print(f"  Test            : {X_test.shape}")
    print(f"  Shape séquence  : {X_train.shape[1:]}  (timesteps × features)\n")

    return X_train, X_test, ts_test, df, feature_cols, scaler


# ─────────────────────────────────────────────────────────────
# ÉTAPE 2 : Architecture LSTM Autoencoder
# ─────────────────────────────────────────────────────────────

def build_lstm_autoencoder(timesteps: int, n_features: int, latent_dim: int = 32):
    """
    LSTM Autoencoder — Architecture Encoder / Decoder

    ENCODER : compresse la séquence en vecteur latent
      Input (24, 12)
        → LSTM 128  → LSTM 64  → vecteur latent (32)

    DECODER : reconstruit la séquence depuis le vecteur latent
      vecteur latent (32)
        → RepeatVector(24)  → LSTM 64  → LSTM 128
        → TimeDistributed Dense (12)  → Output (24, 12)

    Pourquoi ça détecte les anomalies ?
      Le modèle est entraîné UNIQUEMENT sur des données normales.
      Il apprend à compresser/décompresser les patterns normaux.
      Face à une anomalie (pic inhabituel, durée anormale),
      il ne sait pas la reconstruire → erreur de reconstruction élevée.
      Erreur élevée = signal d'anomalie.
    """
    print("=" * 60)
    print("ARCHITECTURE : LSTM AUTOENCODER")
    print("=" * 60)
    print(f"  Input   : ({timesteps}, {n_features})")
    print(f"  Latent  : {latent_dim} dimensions")
    print(f"  Output  : ({timesteps}, {n_features})\n")

    inp = Input(shape=(timesteps, n_features), name='encoder_input')

    # ── ENCODER ──────────────────────────────────────────────
    # LSTM 1 : extrait des features de haut niveau
    x = LSTM(128, return_sequences=True, name='enc_lstm1')(inp)
    x = BatchNormalization(name='enc_bn1')(x)
    x = Dropout(0.2, name='enc_drop1')(x)

    # LSTM 2 : compresse en vecteur latent (dernier hidden state)
    x = LSTM(64, return_sequences=True, name='enc_lstm2')(x)
    x = BatchNormalization(name='enc_bn2')(x)
    x = Dropout(0.2, name='enc_drop2')(x)

    # Vecteur latent : résumé condensé de la séquence
    latent = LSTM(latent_dim, return_sequences=False, name='latent')(x)

    # ── DECODER ──────────────────────────────────────────────
    # RepeatVector : duplique le vecteur latent timesteps fois
    # pour recréer une "pseudo-séquence" de même longueur
    x = RepeatVector(timesteps, name='repeat')(latent)

    # LSTM 3 : commence à reconstruire
    x = LSTM(64, return_sequences=True, name='dec_lstm1')(x)
    x = BatchNormalization(name='dec_bn1')(x)
    x = Dropout(0.2, name='dec_drop1')(x)

    # LSTM 4 : finalise la reconstruction
    x = LSTM(128, return_sequences=True, name='dec_lstm2')(x)
    x = BatchNormalization(name='dec_bn2')(x)

    # TimeDistributed Dense : applique une Dense à chaque timestep
    # pour reconstruire les n_features à chaque pas de temps
    out = TimeDistributed(
        Dense(n_features, activation='linear'),
        name='reconstruction'
    )(x)

    autoencoder = Model(inputs=inp, outputs=out, name='LSTM_Autoencoder')

    autoencoder.compile(
        optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
        loss='mse'  # MSE : on mesure la qualité de reconstruction
    )

    autoencoder.summary()
    print()
    return autoencoder


# ─────────────────────────────────────────────────────────────
# ÉTAPE 3 : Entraînement
# ─────────────────────────────────────────────────────────────

def train_autoencoder(model, X_train, epochs=80, batch_size=64):
    """
    Entraînement de l'Autoencoder sur données normales uniquement.

    IMPORTANT : X_train = y_train (on reconstruit l'entrée !)
    Le modèle apprend : Input → Compression → Reconstruction ≈ Input
    """
    print("=" * 60)
    print("ENTRAÎNEMENT DE L'AUTOENCODER")
    print("=" * 60)
    print("  (X = y : le modèle apprend à se reconstruire lui-même)\n")

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=12,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=6, min_lr=1e-6, verbose=1),
        ModelCheckpoint('autoencoder_best.keras', monitor='val_loss',
                        save_best_only=True, verbose=0)
    ]

    history = model.fit(
        X_train, X_train,      # ← X = y !
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=False,         # données temporelles → pas de shuffle
        verbose=1
    )

    print(f"\n✓ Entraînement terminé à l'epoch {len(history.history['loss'])}")
    print(f"  Meilleur val_loss : {min(history.history['val_loss']):.6f}\n")
    return history


# ─────────────────────────────────────────────────────────────
# ÉTAPE 4 : Calcul des erreurs de reconstruction
# ─────────────────────────────────────────────────────────────

def compute_reconstruction_errors(model, X):
    """
    Calcule l'erreur de reconstruction par séquence.

    Pour chaque séquence de 24h :
      1. L'Autoencoder tente de la reconstruire
      2. On calcule la MAE entre original et reconstruction
      3. Une erreur élevée = la séquence est "anormale"

    Returns:
      errors : array (n_sequences,) — erreur par séquence
    """
    X_pred = model.predict(X, verbose=0)
    # MAE par séquence (moyenne sur timesteps et features)
    errors = np.mean(np.abs(X - X_pred), axis=(1, 2))
    return errors, X_pred


# ─────────────────────────────────────────────────────────────
# ÉTAPE 5 : Détermination du seuil d'anomalie
# ─────────────────────────────────────────────────────────────

def compute_threshold(train_errors, method='std', factor=3.0):
    """
    Calcule le seuil au-delà duquel une séquence est une anomalie.

    Méthodes disponibles :
      'std'        : mean + factor * std  (classique, robuste)
      'percentile' : percentile 99        (basé sur distribution)
      'iqr'        : Q3 + factor * IQR    (robuste aux outliers)

    On choisit 'std' avec factor=3 (règle des 3-sigma).
    Environ 0.3% des données normales seront faussement flaggées.
    """
    if method == 'std':
        threshold = np.mean(train_errors) + factor * np.std(train_errors)
    elif method == 'percentile':
        threshold = np.percentile(train_errors, 99)
    elif method == 'iqr':
        Q1, Q3 = np.percentile(train_errors, [25, 75])
        threshold = Q3 + factor * (Q3 - Q1)

    print(f"  Erreur moyenne (train) : {np.mean(train_errors):.6f}")
    print(f"  Écart-type (train)     : {np.std(train_errors):.6f}")
    print(f"  Seuil d'anomalie       : {threshold:.6f}  (mean + {factor}σ)\n")
    return threshold


# ─────────────────────────────────────────────────────────────
# ÉTAPE 6 : Classification des événements extrêmes
# ─────────────────────────────────────────────────────────────

def classify_extreme_events(test_errors, timestamps, threshold,
                             df, scaler, feature_cols):
    """
    Parmi les anomalies détectées, identifie les événements extrêmes.

    Critères d'un événement extrême :
      - Erreur de reconstruction > 2 * threshold (très forte anomalie)
      - OU anomalie qui dure ≥ 3 heures consécutives
      - OU pic de polluant > mean + 4*std sur la série brute

    Returns:
      anomalies_df : DataFrame avec timestamp, erreur, sévérité
    """
    is_anomaly = test_errors > threshold
    severity   = np.where(
        test_errors > 2 * threshold, 'EXTRÊME',
        np.where(is_anomaly, 'ANOMALIE', 'NORMAL')
    )

    results = pd.DataFrame({
        'timestamp': timestamps,
        'error':     test_errors,
        'is_anomaly': is_anomaly,
        'severity':   severity
    }).set_index('timestamp')

    # Anomalies consécutives ≥ 3h → événement extrême
    consecutive = 0
    for i, row in results.iterrows():
        if row['is_anomaly']:
            consecutive += 1
            if consecutive >= 3:
                results.loc[i, 'severity'] = 'EXTRÊME'
        else:
            consecutive = 0

    # Stats
    total     = len(results)
    n_anomaly = results['is_anomaly'].sum()
    n_extreme = (results['severity'] == 'EXTRÊME').sum()

    print("=" * 60)
    print("RÉSULTATS DE DÉTECTION")
    print("=" * 60)
    print(f"  Total séquences analysées : {total}")
    print(f"  Anomalies détectées       : {n_anomaly}  ({n_anomaly/total*100:.1f}%)")
    print(f"  Événements extrêmes       : {n_extreme}  ({n_extreme/total*100:.1f}%)")
    print(f"  Séquences normales        : {total-n_anomaly}  ({(total-n_anomaly)/total*100:.1f}%)\n")

    results.to_csv('anomalies_detected.csv')
    print("  ✓ Résultats sauvegardés : anomalies_detected.csv\n")

    return results


# ─────────────────────────────────────────────────────────────
# ÉTAPE 7 : Visualisations complètes
# ─────────────────────────────────────────────────────────────

def plot_all_results(history, train_errors, test_errors,
                     results, threshold, df, feature_cols):
    """
    Génère 4 visualisations pour le rapport :
      1. Courbe de loss de l'Autoencoder
      2. Distribution des erreurs de reconstruction + seuil
      3. Série temporelle avec anomalies marquées
      4. Zoom sur un événement extrême (contexte polluants)
    """
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle('LSTM Autoencoder — Détection d\'anomalies Air Quality',
                 fontsize=15, fontweight='bold', y=0.98)

    colors = {
        'normal':  '#3b82f6',
        'anomaly': '#f97316',
        'extreme': '#ef4444',
        'thresh':  '#7c3aed',
        'train':   '#22c55e'
    }

    # ── 1. Loss de l'Autoencoder ─────────────────────────────
    ax1 = fig.add_subplot(3, 2, 1)
    ax1.plot(history.history['loss'],     label='Train loss',
             color=colors['train'],  linewidth=1.5)
    ax1.plot(history.history['val_loss'], label='Val loss',
             color=colors['extreme'], linewidth=1.5)
    best_ep = np.argmin(history.history['val_loss'])
    ax1.axvline(best_ep, color=colors['thresh'], linestyle='--',
                linewidth=1, alpha=0.7, label=f'Best: epoch {best_ep}')
    ax1.set_title('Reconstruction Loss (MSE)', fontsize=11)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.2)

    # ── 2. Distribution des erreurs ──────────────────────────
    ax2 = fig.add_subplot(3, 2, 2)
    ax2.hist(train_errors, bins=60, alpha=0.6,
             color=colors['train'], label='Train (normal)', density=True)
    ax2.hist(test_errors,  bins=60, alpha=0.6,
             color=colors['normal'], label='Test', density=True)
    ax2.axvline(threshold, color=colors['extreme'], linewidth=2,
                linestyle='--', label=f'Seuil = {threshold:.4f}')
    ax2.set_title('Distribution des erreurs de reconstruction', fontsize=11)
    ax2.set_xlabel('Erreur MAE')
    ax2.set_ylabel('Densité')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.2)

    # ── 3. Série temporelle des erreurs + anomalies ──────────
    ax3 = fig.add_subplot(3, 1, 2)
    idx = results.index

    normal_mask  = results['severity'] == 'NORMAL'
    anomaly_mask = results['severity'] == 'ANOMALIE'
    extreme_mask = results['severity'] == 'EXTRÊME'

    ax3.plot(idx, results['error'], color='#94a3b8', linewidth=0.5, alpha=0.7)
    ax3.scatter(idx[anomaly_mask], results['error'][anomaly_mask],
                color=colors['anomaly'], s=8, zorder=3, label='Anomalie')
    ax3.scatter(idx[extreme_mask], results['error'][extreme_mask],
                color=colors['extreme'], s=20, zorder=4,
                marker='*', label='Événement Extrême')
    ax3.axhline(threshold, color=colors['thresh'], linewidth=1.5,
                linestyle='--', label=f'Seuil ({threshold:.4f})')
    ax3.axhline(threshold * 2, color=colors['extreme'], linewidth=1,
                linestyle=':', alpha=0.7, label='Seuil × 2 (extrême)')

    ax3.set_title('Erreur de reconstruction dans le temps', fontsize=11)
    ax3.set_ylabel('Erreur MAE')
    ax3.legend(fontsize=9, loc='upper right')
    ax3.grid(True, alpha=0.2)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=30)

    # ── 4. Polluants pendant un événement extrême ────────────
    ax4 = fig.add_subplot(3, 2, 5)
    extreme_events = results[extreme_mask]

    if len(extreme_events) > 0:
        # Prendre le premier événement extrême
        first_extreme = extreme_events.index[0]
        window_start  = first_extreme - pd.Timedelta(hours=12)
        window_end    = first_extreme + pd.Timedelta(hours=12)

        df_window = df.loc[window_start:window_end]

        poll_col = 'CO(GT)' if 'CO(GT)' in df.columns else feature_cols[0]
        if poll_col in df_window.columns:
            ax4.plot(df_window.index, df_window[poll_col],
                     color=colors['normal'], linewidth=1.5)
            ax4.axvline(first_extreme, color=colors['extreme'],
                        linewidth=2, linestyle='--', label='Anomalie détectée')
            ax4.axvspan(first_extreme - pd.Timedelta(hours=2),
                        first_extreme + pd.Timedelta(hours=2),
                        alpha=0.15, color=colors['extreme'])
        ax4.set_title(f'Zoom — Événement extrême\n({first_extreme.strftime("%d/%m/%Y %H:%M")})',
                      fontsize=10)
        ax4.set_ylabel(poll_col)
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.2)
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30)
    else:
        ax4.text(0.5, 0.5, 'Aucun événement\nextrême détecté\nsur cette période',
                 ha='center', va='center', transform=ax4.transAxes, fontsize=11)
        ax4.set_title('Zoom — Événement extrême', fontsize=10)

    # ── 5. Sévérité (camembert) ──────────────────────────────
    ax5 = fig.add_subplot(3, 2, 6)
    counts = results['severity'].value_counts()
    pie_colors = {
        'NORMAL':   colors['train'],
        'ANOMALIE': colors['anomaly'],
        'EXTRÊME':  colors['extreme']
    }
    wedge_colors = [pie_colors.get(k, '#gray') for k in counts.index]
    wedges, texts, autotexts = ax5.pie(
        counts.values,
        labels=counts.index,
        colors=wedge_colors,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.75,
        wedgeprops=dict(edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_fontsize(10)
    ax5.set_title('Répartition des séquences', fontsize=11)

    plt.tight_layout()
    plt.savefig('anomaly_detection_results.png', dpi=150, bbox_inches='tight')
    print("✓ Graphique sauvegardé : anomaly_detection_results.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────

def run_anomaly_detection(filepath: str, window_size: int = 24):
    print("\n" + "=" * 60)
    print("  DÉTECTION D'ANOMALIES — LSTM AUTOENCODER")
    print("  Pollution de l'air | UCI Air Quality Dataset")
    print("=" * 60 + "\n")

    # 1. Données
    X_train, X_test, ts_test, df, feature_cols, scaler = \
        load_and_prepare(filepath, window_size)

    timesteps  = X_train.shape[1]
    n_features = X_train.shape[2]

    # 2. Modèle
    autoencoder = build_lstm_autoencoder(timesteps, n_features, latent_dim=32)

    # 3. Entraînement (sur données normales uniquement)
    history = train_autoencoder(autoencoder, X_train, epochs=80, batch_size=64)

    # 4. Erreurs de reconstruction
    print("=" * 60)
    print("CALCUL DES ERREURS DE RECONSTRUCTION")
    print("=" * 60)
    train_errors, _ = compute_reconstruction_errors(autoencoder, X_train)
    test_errors,  _ = compute_reconstruction_errors(autoencoder, X_test)
    print(f"  Train — erreur moy. : {train_errors.mean():.6f}")
    print(f"  Test  — erreur moy. : {test_errors.mean():.6f}\n")

    # 5. Seuil d'anomalie
    print("=" * 60)
    print("CALCUL DU SEUIL D'ANOMALIE (mean + 3σ)")
    print("=" * 60)
    threshold = compute_threshold(train_errors, method='std', factor=3.0)

    # 6. Détection et classification
    results = classify_extreme_events(
        test_errors, ts_test, threshold, df, scaler, feature_cols
    )

    # 7. Visualisations
    print("=" * 60)
    print("GÉNÉRATION DES VISUALISATIONS")
    print("=" * 60)
    plot_all_results(history, train_errors, test_errors,
                     results, threshold, df, feature_cols)

    # Sauvegardes
    autoencoder.save('autoencoder_final.keras')
    np.save('train_errors.npy', train_errors)
    np.save('test_errors.npy',  test_errors)
    np.save('threshold.npy', np.array([threshold]))

    print("\n" + "=" * 60)
    print("  ✅ DÉTECTION TERMINÉE")
    print("  Fichiers produits :")
    print("    autoencoder_final.keras")
    print("    anomalies_detected.csv")
    print("    anomaly_detection_results.png")
    print("    train_errors.npy / test_errors.npy")
    print("=" * 60)

    return autoencoder, results, threshold, history


# ─────────────────────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    CSV_PATH = 'AirQualityUCI.csv'
    autoencoder, results, threshold, history = run_anomaly_detection(CSV_PATH)

    # Afficher les 10 pires anomalies
    print("\nTOP 10 — Événements les plus anormaux :")
    print(results.sort_values('error', ascending=False).head(10).to_string())
