=============================================================
  PROJET PFE — DETECTION D'ANOMALIES DE POLLUTION DE L'AIR
  Deep Learning — LSTM Autoencoder
=============================================================

REALISE PAR : ERASEKH Ilyass, AKABBAB Hiba
ENCADRE PAR : Prof. [a completer]
ETABLISSEMENT : Faculte des Sciences Ben M'Sick (FSBM)
               Universite Hassan II de Casablanca
FORMATION : Licence d'Excellence en Intelligence Artificielle
ANNEE : 2025 - 2026

-------------------------------------------------------------
1. DESCRIPTION DU PROJET
-------------------------------------------------------------

Ce projet utilise le Deep Learning pour detecter automatiquement
les anomalies et evenements extremes lies a la pollution de l'air,
afin de prevenir les risques pour la sante publique.

Approche : LSTM Autoencoder (apprentissage non supervise)
Principe : le modele apprend les patterns NORMAUX de pollution.
Face a une anomalie, il echoue a la reconstruire -> erreur elevee
= signal d'alerte.

-------------------------------------------------------------
2. DATASET
-------------------------------------------------------------

Source : UCI Air Quality Dataset (Kaggle / UCI Repository)
- 9358 mesures horaires
- Periode : Mars 2004 - Avril 2005 (ville italienne)
- 12 features : CO, NOx, NO2, Benzene, capteurs chimiques,
  temperature, humidite

Lien de telechargement :
https://www.kaggle.com/datasets/fedesoriano/air-quality-data-set

-------------------------------------------------------------
3. STRUCTURE DU PROJET (dossier ZIP)
-------------------------------------------------------------

01_dataset/
    - anomalies_detected.csv  (resultats de detection)
    - README_DATASET.txt      (lien vers dataset source)

02_code_source/
    - data_preparation.py     (nettoyage + preprocessing)
    - anomaly_detector.py     (modele LSTM Autoencoder)
    - dashboard.py            (demo Streamlit interactive)
    - morocco_demo.py         (demo donnees marocaines)
    - lstm_model.py           (variante prediction AQI)
    - LANCER_DASHBOARD.bat    (executable Windows)
    - colab_guides/           (instructions Google Colab)

03_architecture_modele/
    - ARCHITECTURE.md             (architecture detaillee)
    - anomaly_detection_results.png (graphiques resultats)

04_resultats/
    - Rapport_Final_PFE.docx   (rapport complet)
    - Page_de_garde.docx       (page de garde officielle FSBM)
    - Poster_PFE.pdf           (poster scientifique)
    - Presentation_PFE.pptx    (presentation soutenance)

05_documentation/
    - README.txt               (ce fichier)
    - LIEN_GITHUB.txt           (lien du depot)

-------------------------------------------------------------
4. INSTALLATION ET EXECUTION
-------------------------------------------------------------

Prerequis : Python 3.10+ (eviter 3.13+, incompatible TensorFlow)

Installation des dependances :
    pip install pandas numpy scikit-learn tensorflow
    pip install matplotlib seaborn streamlit joblib

Etapes d'execution :

  1) Preparation des donnees :
     python data_preparation.py

  2) Entrainement + detection (recommande sur Google Colab GPU) :
     python anomaly_detector.py

  3) Lancement du dashboard de demonstration :
     python -m streamlit run dashboard.py
     -> ouverture automatique sur http://localhost:8501

  Sur Windows, double-cliquer sur LANCER_DASHBOARD.bat
  lance automatiquement les etapes 2 et 3.

-------------------------------------------------------------
5. ARCHITECTURE DU MODELE (resume)
-------------------------------------------------------------

LSTM Autoencoder :
  Encoder : LSTM(128) -> LSTM(64) -> LSTM(32, vecteur latent)
  Decoder : RepeatVector -> LSTM(64) -> LSTM(128) -> Dense(12)

Seuil d'anomalie = mean(erreur_train) + 3 * std(erreur_train)

Classification :
  NORMAL   : erreur <= seuil
  ANOMALIE : erreur > seuil
  EXTREME  : erreur > 2x seuil OU >= 3h consecutives

-------------------------------------------------------------
6. RESULTATS OBTENUS
-------------------------------------------------------------

Sur le test set (avril-mai 2004) :
  NORMAL   : 70 sequences (80.5%)
  EXTREME  : 15 sequences (17.2%)
  ANOMALIE : 2 sequences  (2.3%)

Evenement extreme majeur detecte :
  09/04/2004 19h00 -> 10/04/2004 11h00 (17h consecutives)
  Erreur de reconstruction max : 0.2828

-------------------------------------------------------------
7. DEPOT GITHUB
-------------------------------------------------------------

Voir fichier LIEN_GITHUB.txt dans ce meme dossier.

-------------------------------------------------------------
8. CONTACT
-------------------------------------------------------------

ERASEKH Ilyass
AKABBAB Hiba

=============================================================
