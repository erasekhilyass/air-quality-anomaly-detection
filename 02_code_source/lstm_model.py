"""
=============================================================
  PROJET : Détection de pollution par Deep Learning
  ÉTAPE  : Jour 3 — Architecture LSTM complète
  Input  : X_train/val/test.npy  (produits par data_preparation.py)
  Output : best_model.keras + training_history.png
=============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Bidirectional, Dense,
    Dropout, BatchNormalization, concatenate
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau,
    ModelCheckpoint, TensorBoard
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import tensorflow.keras.backend as K


# ─────────────────────────────────────────────────────────────
# REPRODUCTIBILITÉ
# ─────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ─────────────────────────────────────────────────────────────
# ÉTAPE 1 : Chargement des données préparées
# ─────────────────────────────────────────────────────────────

def load_prepared_data():
    """
    Charge les tenseurs numpy produits par data_preparation.py
    """
    print("=" * 60)
    print("CHARGEMENT DES DONNÉES")
    print("=" * 60)

    X_train = np.load('X_train.npy')
    y_train = np.load('y_train.npy')
    X_val   = np.load('X_val.npy')
    y_val   = np.load('y_val.npy')
    X_test  = np.load('X_test.npy')
    y_test  = np.load('y_test.npy')

    print(f"✓ Train  : X={X_train.shape}  y={y_train.shape}")
    print(f"✓ Val    : X={X_val.shape}    y={y_val.shape}")
    print(f"✓ Test   : X={X_test.shape}   y={y_test.shape}")

    # Infos utiles pour construire le modèle
    timesteps  = X_train.shape[1]   # 24
    n_features = X_train.shape[2]   # 12
    horizon    = y_train.shape[1]   # 6

    print(f"\n  Fenêtre temporelle : {timesteps}h")
    print(f"  Nb features       : {n_features}")
    print(f"  Horizon prédit    : {horizon}h\n")

    return X_train, y_train, X_val, y_val, X_test, y_test, timesteps, n_features, horizon


# ─────────────────────────────────────────────────────────────
# ÉTAPE 2 : Métriques personnalisées
# ─────────────────────────────────────────────────────────────

def rmse(y_true, y_pred):
    """Root Mean Squared Error — sensible aux grandes erreurs"""
    return K.sqrt(K.mean(K.square(y_pred - y_true)))


def mae_metric(y_true, y_pred):
    """Mean Absolute Error"""
    return K.mean(K.abs(y_pred - y_true))


# ─────────────────────────────────────────────────────────────
# ÉTAPE 3 : Architecture Bi-LSTM
# ─────────────────────────────────────────────────────────────

def build_bilstm_model(timesteps: int, n_features: int, horizon: int):
    """
    Architecture Bidirectional LSTM pour prédiction de séries temporelles.

    Pourquoi Bidirectionnel ?
      Un LSTM classique lit la séquence de gauche à droite (passé → présent).
      Le Bi-LSTM lit aussi de droite à gauche — il capture des patterns
      qui semblent plus clairs "en regardant en arrière" dans la séquence.
      Pour de l'AQI horaire avec des patterns matin/soir, ça aide beaucoup.

    Architecture :
      Input (24, 12)
        │
        ├─ Bi-LSTM 128 units → BatchNorm → Dropout(0.3)
        │
        ├─ Bi-LSTM 64 units  → BatchNorm → Dropout(0.2)
        │
        ├─ Dense 64 (ReLU) + L2
        ├─ Dense 32 (ReLU)
        │
        └─ Output 6 (linear) ← AQI pour les 6 prochaines heures
    """
    print("=" * 60)
    print("CONSTRUCTION DU MODÈLE Bi-LSTM")
    print("=" * 60)

    inp = Input(shape=(timesteps, n_features), name='input_sequence')

    # ── Couche 1 : Bi-LSTM large ─────────────────────────────
    # return_sequences=True : retourne toute la séquence pour
    # alimenter la couche LSTM suivante
    x = Bidirectional(
        LSTM(128, return_sequences=True, kernel_regularizer=l2(1e-4)),
        name='bilstm_1'
    )(inp)
    x = BatchNormalization(name='bn_1')(x)
    x = Dropout(0.3, name='drop_1')(x)

    # ── Couche 2 : Bi-LSTM plus petite ───────────────────────
    # return_sequences=False : retourne uniquement le dernier
    # état caché → vecteur condensé de la séquence entière
    x = Bidirectional(
        LSTM(64, return_sequences=False, kernel_regularizer=l2(1e-4)),
        name='bilstm_2'
    )(x)
    x = BatchNormalization(name='bn_2')(x)
    x = Dropout(0.2, name='drop_2')(x)

    # ── Couches Dense : décodage vers l'horizon ──────────────
    x = Dense(64, activation='relu', kernel_regularizer=l2(1e-4), name='dense_1')(x)
    x = Dense(32, activation='relu', name='dense_2')(x)

    # ── Sortie : AQI normalisé pour horizon=6h ───────────────
    # activation='linear' car on prédit une valeur continue (régression)
    out = Dense(horizon, activation='linear', name='output')(x)

    model = Model(inputs=inp, outputs=out, name='BiLSTM_AQI')

    # ── Compilation ──────────────────────────────────────────
    model.compile(
        optimizer=Adam(learning_rate=1e-3, clipnorm=1.0),
        loss='huber',          # moins sensible aux outliers que MSE
        metrics=[rmse, mae_metric]
    )

    model.summary()
    print()
    return model


# ─────────────────────────────────────────────────────────────
# BONUS : Architecture CNN-LSTM (alternative plus rapide)
# ─────────────────────────────────────────────────────────────

def build_cnn_lstm_model(timesteps: int, n_features: int, horizon: int):
    """
    CNN-LSTM : le CNN extrait des features locales (patterns sur quelques heures),
    le LSTM capture la dynamique longue durée.
    
    Avantage : 2-3x plus rapide à entraîner que le Bi-LSTM pur.
    Usage : bon point de départ / baseline rapide.
    """
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten

    inp = Input(shape=(timesteps, n_features), name='input_sequence')

    # CNN : extrait des patterns locaux (fenêtres de 3h)
    x = Conv1D(64, kernel_size=3, activation='relu', padding='same', name='conv_1')(inp)
    x = Conv1D(32, kernel_size=3, activation='relu', padding='same', name='conv_2')(x)
    x = MaxPooling1D(pool_size=2, name='pool')(x)
    x = Dropout(0.2)(x)

    # LSTM : capture la dynamique temporelle après extraction CNN
    x = LSTM(64, return_sequences=False, name='lstm')(x)
    x = Dropout(0.2)(x)

    x = Dense(32, activation='relu')(x)
    out = Dense(horizon, activation='linear', name='output')(x)

    model = Model(inputs=inp, outputs=out, name='CNN_LSTM_AQI')
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='huber',
        metrics=[rmse, mae_metric]
    )
    return model


# ─────────────────────────────────────────────────────────────
# ÉTAPE 4 : Callbacks d'entraînement
# ─────────────────────────────────────────────────────────────

def get_callbacks(model_name: str = 'best_model'):
    """
    Callbacks pour un entraînement robuste :

    EarlyStopping      → arrête si val_loss ne s'améliore plus (patience=15)
    ReduceLROnPlateau  → divise le lr par 2 si stagnation (patience=7)
    ModelCheckpoint    → sauvegarde automatiquement le meilleur modèle
    """
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,   # revient aux meilleurs poids à la fin
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,                  # lr = lr / 2
            patience=7,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=f'{model_name}.keras',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
    ]
    return callbacks


# ─────────────────────────────────────────────────────────────
# ÉTAPE 5 : Entraînement
# ─────────────────────────────────────────────────────────────

def train_model(model, X_train, y_train, X_val, y_val,
                epochs=100, batch_size=64, model_name='best_model'):
    """
    Lance l'entraînement avec early stopping.

    batch_size=64 : bon compromis vitesse/stabilité du gradient
    epochs=100    : l'early stopping arrêtera bien avant en pratique
    """
    print("=" * 60)
    print("ENTRAÎNEMENT")
    print("=" * 60)
    print(f"  Epochs max  : {epochs}")
    print(f"  Batch size  : {batch_size}")
    print(f"  Early stop  : patience=15 sur val_loss\n")

    callbacks = get_callbacks(model_name)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=False,        # NE PAS shuffler — données temporelles !
        verbose=1
    )

    print(f"\n✓ Entraînement terminé à l'epoch {len(history.history['loss'])}")
    best_val = min(history.history['val_loss'])
    print(f"  Meilleur val_loss : {best_val:.4f}")

    return history


# ─────────────────────────────────────────────────────────────
# ÉTAPE 6 : Visualisation des courbes d'entraînement
# ─────────────────────────────────────────────────────────────

def plot_training(history, save_path='training_history.png'):
    """
    Visualise loss + RMSE sur train et validation.
    
    Ce qu'on cherche :
      ✓ Les deux courbes (train/val) descendent ensemble
      ✓ Pas de grand écart entre train et val (overfitting)
      ✓ Les courbes se stabilisent (convergence)
    
    Signaux d'alarme :
      ✗ val_loss remonte alors que train_loss descend → overfitting
      ✗ Les deux restent hautes → underfitting (modèle trop simple)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Courbes d\'entraînement — Bi-LSTM AQI', fontsize=13, fontweight='bold')

    # Loss (Huber)
    ax1 = axes[0]
    ax1.plot(history.history['loss'],     label='Train loss', color='#3b82f6', linewidth=1.5)
    ax1.plot(history.history['val_loss'], label='Val loss',   color='#ef4444', linewidth=1.5)
    ax1.set_title('Loss (Huber)', fontsize=11)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    best_epoch = np.argmin(history.history['val_loss'])
    ax1.axvline(best_epoch, color='#22c55e', linestyle='--', linewidth=1, label=f'Best epoch {best_epoch}')
    ax1.legend()

    # RMSE
    ax2 = axes[1]
    rmse_key     = [k for k in history.history if 'rmse' in k and 'val' not in k][0]
    val_rmse_key = [k for k in history.history if 'rmse' in k and 'val' in k][0]
    ax2.plot(history.history[rmse_key],     label='Train RMSE', color='#3b82f6', linewidth=1.5)
    ax2.plot(history.history[val_rmse_key], label='Val RMSE',   color='#ef4444', linewidth=1.5)
    ax2.set_title('RMSE', fontsize=11)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('RMSE')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Graphique sauvegardé : {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
# ÉTAPE 7 : Évaluation sur le test set
# ─────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, aqi_scaler):
    """
    Évalue le modèle sur le test set et dénormalise les prédictions
    pour obtenir des valeurs AQI réelles (0-500).
    """
    print("=" * 60)
    print("ÉVALUATION SUR LE TEST SET")
    print("=" * 60)

    # Prédictions normalisées
    y_pred_scaled = model.predict(X_test, verbose=0)

    # Dénormalisation → valeurs AQI réelles
    # On reshape car aqi_scaler attend (n, 1)
    y_pred_real = aqi_scaler.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).reshape(y_pred_scaled.shape)

    y_test_real = aqi_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).reshape(y_test.shape)

    # Métriques sur les valeurs réelles
    mae  = np.mean(np.abs(y_pred_real - y_test_real))
    rmse = np.sqrt(np.mean((y_pred_real - y_test_real) ** 2))
    r2   = 1 - np.sum((y_test_real - y_pred_real)**2) / np.sum((y_test_real - y_test_real.mean())**2)

    print(f"  MAE   : {mae:.2f}  (erreur moyenne en points AQI)")
    print(f"  RMSE  : {rmse:.2f} (erreur quadratique)")
    print(f"  R²    : {r2:.4f} (1.0 = parfait)\n")

    # Visualisation prédictions vs réel (1ère heure de l'horizon)
    plt.figure(figsize=(14, 5))
    n_show = min(500, len(y_test_real))
    plt.plot(y_test_real[:n_show, 0], label='AQI réel',    color='#3b82f6', linewidth=1)
    plt.plot(y_pred_real[:n_show, 0], label='AQI prédit',  color='#ef4444', linewidth=1, alpha=0.8)
    plt.title('Prédictions vs Réel — Horizon t+1h (test set)', fontsize=12)
    plt.xlabel('Heure')
    plt.ylabel('AQI')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_vs_real.png', dpi=150)
    plt.show()

    return {'mae': mae, 'rmse': rmse, 'r2': r2,
            'y_pred': y_pred_real, 'y_true': y_test_real}


# ─────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────

def run_training_pipeline():
    print("\n" + "=" * 60)
    print("  PIPELINE LSTM — AIR QUALITY PREDICTION")
    print("=" * 60 + "\n")

    # 1. Données
    X_train, y_train, X_val, y_val, X_test, y_test, \
        timesteps, n_features, horizon = load_prepared_data()

    # 2. Modèle
    model = build_bilstm_model(timesteps, n_features, horizon)

    # 3. Entraînement
    history = train_model(
        model, X_train, y_train, X_val, y_val,
        epochs=100, batch_size=64
    )

    # 4. Courbes
    plot_training(history)

    # 5. Évaluation
    import joblib
    aqi_scaler = joblib.load('aqi_scaler.pkl')
    metrics = evaluate_model(model, X_test, y_test, aqi_scaler)

    print("\n" + "=" * 60)
    print("  ✅ ENTRAÎNEMENT TERMINÉ")
    print(f"  Modèle sauvegardé : best_model.keras")
    print("=" * 60)

    return model, history, metrics


# ─────────────────────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    model, history, metrics = run_training_pipeline()
