"""
=============================================================
  DEMO LOCAL — Détection d'anomalies Air Quality
  Lancer : streamlit run dashboard.py
  URL     : http://localhost:8501
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="Air Quality — Anomaly Detection",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8fafc; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 4px solid;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }
    .stMetric { background: white; border-radius: 10px; padding: 12px; }
    .alert-normal  { background:#f0fdf4; border:1px solid #86efac; border-radius:8px; padding:10px 14px; color:#166534; }
    .alert-anomaly { background:#fff7ed; border:1px solid #fdba74; border-radius:8px; padding:10px 14px; color:#9a3412; }
    .alert-extreme { background:#fef2f2; border:1px solid #fca5a5; border-radius:8px; padding:10px 14px; color:#991b1b; }
    h1 { color: #0d1b2a !important; }
    .stSidebar { background-color: #0d1b2a !important; }
</style>
""", unsafe_allow_html=True)


# ── LOAD DATA ─────────────────────────────────────────────────

@st.cache_data
def load_csv(filepath):
    import io
    # Read raw content and try all separators
    if hasattr(filepath, 'read'):
        raw = filepath.read()
        if isinstance(raw, bytes):
            raw = raw.decode('utf-8', errors='replace')
        filepath.seek(0)
    else:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            raw = f.read()

    df = None
    for sep, dec in [(';', ','), (';', '.'), (',', '.'), ('\t', '.')]:
        try:
            tmp = pd.read_csv(io.StringIO(raw), sep=sep, decimal=dec, low_memory=False)
            if tmp.shape[1] >= 3 and tmp.shape[0] >= 10:
                df = tmp
                break
        except Exception:
            continue

    if df is None:
        raise ValueError("Impossible de lire le CSV.")

    df.dropna(axis=1, how='all', inplace=True)
    df.dropna(axis=0, how='all', inplace=True)

    # Normalize column names (strip spaces)
    df.columns = df.columns.str.strip()

    # Find Time and Date columns case-insensitively
    time_col = next((c for c in df.columns if c.lower() == 'time'), None)
    date_col = next((c for c in df.columns if c.lower() == 'date'), None)

    if time_col and date_col:
        df[time_col] = df[time_col].astype(str).str.replace('.', ':', regex=False)
        df['Datetime'] = pd.to_datetime(
            df[date_col].astype(str) + ' ' + df[time_col].astype(str),
            format='%d/%m/%Y %H:%M:%S', errors='coerce'
        )
        df.dropna(subset=['Datetime'], inplace=True)
        df.set_index('Datetime', inplace=True)
        df.drop(columns=[date_col, time_col], inplace=True)
    else:
        # Try parsing first column as datetime directly
        first_col = df.columns[0]
        df['Datetime'] = pd.to_datetime(df[first_col], errors='coerce')
        df.dropna(subset=['Datetime'], inplace=True)
        df.set_index('Datetime', inplace=True)
        df.drop(columns=[first_col], inplace=True)

    df.sort_index(inplace=True)
    df.replace(-200, np.nan, inplace=True)
    df.interpolate(method='linear', limit=3, inplace=True)
    df.ffill(limit=6, inplace=True)
    df.bfill(limit=6, inplace=True)
    df.dropna(inplace=True)
    return df


@st.cache_data
def load_results():
    if os.path.exists('anomalies_detected.csv'):
        return pd.read_csv('anomalies_detected.csv', index_col=0, parse_dates=True)
    return None


@st.cache_data
def load_errors():
    if os.path.exists('test_errors.npy') and os.path.exists('train_errors.npy'):
        return np.load('train_errors.npy'), np.load('test_errors.npy')
    return None, None


@st.cache_data
def load_threshold():
    if os.path.exists('threshold.npy'):
        return float(np.load('threshold.npy')[0])
    return None


# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌫️ Air Quality Demo")
    st.markdown("---")

    # Upload CSV
    st.markdown("### 📂 Dataset")
    uploaded = st.file_uploader("Upload AirQualityUCI.csv", type=['csv'])

    st.markdown("---")
    st.markdown("### ⚙️ Paramètres")
    threshold_factor = st.slider("Facteur σ (seuil)", 1.0, 5.0, 3.0, 0.1,
                                  help="Seuil = mean + factor × std")

    st.markdown("---")
    st.markdown("### 📊 Résultats modèle")
    st.caption("Fichiers produits par anomaly_detector.py")

    has_results  = os.path.exists('anomalies_detected.csv')
    has_errors   = os.path.exists('test_errors.npy')
    has_thresh   = os.path.exists('threshold.npy')

    st.markdown(f"{'✅' if has_results else '❌'} anomalies_detected.csv")
    st.markdown(f"{'✅' if has_errors  else '❌'} test_errors.npy")
    st.markdown(f"{'✅' if has_thresh  else '❌'} threshold.npy")

    st.markdown("---")
    st.markdown("**Projet** : Deep Learning\n\n**Modèle** : LSTM Autoencoder\n\n**Dataset** : UCI Air Quality")


# ── MAIN ──────────────────────────────────────────────────────
st.title("🌫️ Détection d'anomalies — Pollution de l'air")
st.caption("LSTM Autoencoder · UCI Air Quality Dataset · Demo locale")

# Load data
if uploaded:
    df = load_csv(uploaded)
elif os.path.exists('AirQualityUCI.csv'):
    df = load_csv('AirQualityUCI.csv')
else:
    df = None

results     = load_results()
train_err, test_err = load_errors()
saved_thresh = load_threshold()

# ── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Vue générale",
    "🔍 Anomalies détectées",
    "📈 Erreurs de reconstruction",
    "🎛️ Simulateur"
])


# ═════════════════════════════════════════════════════════════
# TAB 1 — VUE GÉNÉRALE
# ═════════════════════════════════════════════════════════════
with tab1:
    if df is None:
        st.warning("⬅️ Upload **AirQualityUCI.csv** dans la sidebar pour commencer.")
    else:
        # KPIs
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📏 Mesures", f"{len(df):,}")
        col2.metric("📅 Période", f"{(df.index.max()-df.index.min()).days} jours")
        col3.metric("🧪 Features", len(df.columns))
        col4.metric("🕐 Fréquence", "1 heure")

        st.markdown("---")

        # Série temporelle
        poll_cols = [c for c in ['CO(GT)', 'NO2(GT)', 'NOx(GT)', 'C6H6(GT)'] if c in df.columns]
        selected_pol = st.selectbox("Polluant à afficher", poll_cols)

        fig, ax = plt.subplots(figsize=(12, 3.5))
        ax.plot(df.index, df[selected_pol], color='#0d9488', linewidth=0.7, alpha=0.9)
        ax.set_title(f'Évolution de {selected_pol}', fontsize=12, fontweight='bold')
        ax.set_ylabel(selected_pol)
        ax.grid(True, alpha=0.2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Profil horaire
        st.markdown("#### 🕐 Profil horaire moyen")
        fig2, ax2 = plt.subplots(figsize=(12, 3))
        hourly = df.groupby(df.index.hour)[selected_pol].mean()
        ax2.fill_between(hourly.index, hourly.values, alpha=0.2, color='#6366f1')
        ax2.plot(hourly.index, hourly.values, color='#6366f1', linewidth=2, marker='o', markersize=4)
        ax2.axvspan(7, 9, alpha=0.1, color='red', label='Rush matin')
        ax2.axvspan(17, 19, alpha=0.1, color='orange', label='Rush soir')
        ax2.set_xlabel('Heure')
        ax2.set_ylabel(f'{selected_pol} moyen')
        ax2.set_xticks(range(0, 24))
        ax2.legend()
        ax2.grid(True, alpha=0.2)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        # Stats
        st.markdown("#### 📋 Statistiques descriptives")
        st.dataframe(df[poll_cols].describe().round(3), use_container_width=True)


# ═════════════════════════════════════════════════════════════
# TAB 2 — ANOMALIES DÉTECTÉES
# ═════════════════════════════════════════════════════════════
with tab2:
    if results is None:
        st.info("ℹ️ Lance d'abord **anomaly_detector.py** pour générer `anomalies_detected.csv`.")
    else:
        # KPIs anomalies
        n_total   = len(results)
        n_anomaly = (results['severity'] == 'ANOMALIE').sum()
        n_extreme = (results['severity'] == 'EXTRÊME').sum()
        n_normal  = (results['severity'] == 'NORMAL').sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total séquences",  f"{n_total:,}")
        c2.metric("✅ Normales",       f"{n_normal:,}", f"{n_normal/n_total*100:.1f}%")
        c3.metric("⚠️ Anomalies",     f"{n_anomaly:,}", f"{n_anomaly/n_total*100:.1f}%")
        c4.metric("🚨 Extrêmes",      f"{n_extreme:,}", f"{n_extreme/n_total*100:.1f}%")

        st.markdown("---")

        thresh = saved_thresh or (results['error'].mean() + threshold_factor * results['error'].std())

        # Timeline des anomalies
        st.markdown("#### 📈 Erreur de reconstruction dans le temps")
        fig, ax = plt.subplots(figsize=(12, 4))

        normal_m  = results['severity'] == 'NORMAL'
        anomaly_m = results['severity'] == 'ANOMALIE'
        extreme_m = results['severity'] == 'EXTRÊME'

        ax.plot(results.index, results['error'], color='#94a3b8', linewidth=0.5, alpha=0.6)
        ax.scatter(results.index[anomaly_m], results['error'][anomaly_m],
                   color='#f97316', s=10, zorder=3, label=f'Anomalie ({n_anomaly})')
        ax.scatter(results.index[extreme_m], results['error'][extreme_m],
                   color='#ef4444', s=30, zorder=4, marker='*', label=f'Extrême ({n_extreme})')
        ax.axhline(thresh, color='#7c3aed', linewidth=1.5, linestyle='--',
                   label=f'Seuil ({thresh:.4f})')
        ax.axhline(thresh * 2, color='#ef4444', linewidth=1, linestyle=':',
                   alpha=0.7, label='Seuil ×2')
        ax.set_ylabel('Erreur MAE')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("---")

        # Top événements extrêmes
        st.markdown("#### 🚨 Top 10 — Événements les plus anormaux")
        top10 = results.sort_values('error', ascending=False).head(10)
        top10_display = top10.copy()
        top10_display['error'] = top10_display['error'].round(5)

        def color_severity(val):
            if val == 'EXTRÊME':
                return 'background-color: #fef2f2; color: #991b1b; font-weight: bold'
            elif val == 'ANOMALIE':
                return 'background-color: #fff7ed; color: #9a3412'
            return 'background-color: #f0fdf4; color: #166534'

        st.dataframe(
            top10_display.style.map(color_severity, subset=['severity']),
            use_container_width=True
        )

        # Filtre par niveau
        st.markdown("---")
        st.markdown("#### 🔎 Filtrer par niveau")
        level = st.radio("Niveau", ['Tous', 'NORMAL', 'ANOMALIE', 'EXTRÊME'], horizontal=True)
        filtered = results if level == 'Tous' else results[results['severity'] == level]
        st.dataframe(filtered.tail(100), use_container_width=True)
        st.caption(f"{len(filtered):,} séquences affichées")


# ═════════════════════════════════════════════════════════════
# TAB 3 — ERREURS DE RECONSTRUCTION
# ═════════════════════════════════════════════════════════════
with tab3:
    if train_err is None:
        st.info("ℹ️ Lance d'abord **anomaly_detector.py** pour générer `train_errors.npy` et `test_errors.npy`.")
    else:
        thresh = saved_thresh or (train_err.mean() + threshold_factor * train_err.std())

        c1, c2, c3 = st.columns(3)
        c1.metric("Erreur moy. train", f"{train_err.mean():.5f}")
        c2.metric("Erreur moy. test",  f"{test_err.mean():.5f}")
        c3.metric("Seuil calculé",     f"{thresh:.5f}")

        st.markdown("---")

        # Distribution
        st.markdown("#### 📊 Distribution des erreurs de reconstruction")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(train_err, bins=60, alpha=0.6, color='#22c55e',
                label='Train (normal)', density=True)
        ax.hist(test_err,  bins=60, alpha=0.6, color='#3b82f6',
                label='Test', density=True)
        ax.axvline(thresh, color='#7c3aed', linewidth=2,
                   linestyle='--', label=f'Seuil = {thresh:.4f}')
        ax.axvline(thresh * 2, color='#ef4444', linewidth=1.5,
                   linestyle=':', label=f'Seuil ×2 = {thresh*2:.4f}')
        ax.set_xlabel('Erreur MAE')
        ax.set_ylabel('Densité')
        ax.legend()
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Explication
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            #### Comment lire ce graphique ?
            - **Vert** = erreurs sur données d'entraînement (normales)
            - **Bleu** = erreurs sur données de test
            - **Ligne violette** = seuil d'anomalie (mean + 3σ)
            - **Ligne rouge** = seuil extrême (×2)

            Tout ce qui dépasse la ligne violette est détecté comme anomalie.
            """)
        with col2:
            st.markdown(f"""
            #### Statistiques
            | | Train | Test |
            |--|--|--|
            | Moyenne | {train_err.mean():.5f} | {test_err.mean():.5f} |
            | Std | {train_err.std():.5f} | {test_err.std():.5f} |
            | Max | {train_err.max():.5f} | {test_err.max():.5f} |
            | Min | {train_err.min():.5f} | {test_err.min():.5f} |
            """)


# ═════════════════════════════════════════════════════════════
# TAB 4 — SIMULATEUR
# ═════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### 🎛️ Simulateur de détection en temps réel")
    st.caption("Ajuste les valeurs des polluants pour voir la classification du système")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Polluants**")
        co   = st.slider("CO (mg/m³)",     0.0, 15.0, 2.5, 0.1)
        no2  = st.slider("NO2 (µg/m³)",    0,   400,  80,  5)
        nox  = st.slider("NOx (µg/m³)",    0,   1000, 150, 10)
        benz = st.slider("Benzène (µg/m³)",0.0, 60.0, 6.0, 0.5)

        st.markdown("**Météo**")
        temp = st.slider("Température (°C)", -5.0, 45.0, 18.0, 0.5)
        hum  = st.slider("Humidité (%)",      0,   100,  60,   1)

    with col2:
        # Score simplifié
        score = (co/15)*250 + (no2/400)*150 + (benz/60)*100
        score = min(score, 500)

        # Simuler une "erreur de reconstruction"
        sim_err = score / 5000.0
        ref_thresh = saved_thresh if saved_thresh else 0.08
        sim_thresh2 = ref_thresh * 2

        st.markdown("**Score de pollution simulé**")

        # Gauge visuelle
        pct = min(score / 500, 1.0)
        color = "#22c55e" if pct < 0.33 else "#f97316" if pct < 0.66 else "#ef4444"

        st.markdown(f"""
        <div style="background:#f1f5f9;border-radius:8px;height:28px;overflow:hidden;margin-bottom:10px">
            <div style="background:{color};height:100%;width:{pct*100:.1f}%;
                        transition:width 0.3s;border-radius:8px;
                        display:flex;align-items:center;padding-left:10px">
                <span style="color:white;font-weight:bold;font-size:13px">{score:.0f} / 500</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Classification
        if sim_err <= ref_thresh:
            st.markdown(f"""
            <div class="alert-normal">
                <strong>✅ NORMAL</strong><br>
                Erreur simulée : {sim_err:.4f} ≤ seuil {ref_thresh:.4f}<br>
                Qualité de l'air acceptable — aucune alerte
            </div>
            """, unsafe_allow_html=True)
        elif sim_err <= sim_thresh2:
            st.markdown(f"""
            <div class="alert-anomaly">
                <strong>⚠️ ANOMALIE</strong><br>
                Erreur simulée : {sim_err:.4f} > seuil {ref_thresh:.4f}<br>
                Pic détecté — surveiller l'évolution
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-extreme">
                <strong>🚨 ÉVÉNEMENT EXTRÊME</strong><br>
                Erreur simulée : {sim_err:.4f} > 2×seuil {sim_thresh2:.4f}<br>
                Urgence sanitaire — déclencher les alertes !
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**Valeurs saisies**")
        st.dataframe(pd.DataFrame({
            'Polluant': ['CO', 'NO2', 'NOx', 'Benzène', 'Température', 'Humidité'],
            'Valeur': [co, no2, nox, benz, temp, hum],
            'Unité': ['mg/m³', 'µg/m³', 'µg/m³', 'µg/m³', '°C', '%']
        }), use_container_width=True, hide_index=True)
