# Architecture du modele — LSTM Autoencoder

## Vue d'ensemble

Input (24, 12)
  |
  +-- ENCODER
  |    +-- LSTM 128 units -> BatchNorm -> Dropout(0.2)
  |    +-- LSTM 64  units -> BatchNorm -> Dropout(0.2)
  |    +-- LSTM 32  units  <- vecteur latent
  |
  +-- DECODER
  |    +-- RepeatVector(24)
  |    +-- LSTM 64  units -> BatchNorm -> Dropout(0.2)
  |    +-- LSTM 128 units -> BatchNorm
  |
  +-- TimeDistributed Dense(12) -> Reconstruction (24, 12)

## Hyperparametres

| Parametre       | Valeur                  |
|-----------------|--------------------------|
| Epochs max       | 80 (early stopping: 77) |
| Batch size       | 64                       |
| Optimizer        | Adam (lr=1e-3, clipnorm=1.0) |
| Loss             | MSE                      |
| Seed             | 42                        |
| Shuffle          | False (donnees temporelles) |

## Detection d'anomalies

Seuil = mean(erreurs_train) + 3 * std(erreurs_train) = 0.2053

| Niveau    | Regle                                  |
|-----------|------------------------------------------|
| NORMAL    | erreur <= seuil                          |
| ANOMALIE  | erreur > seuil                           |
| EXTREME   | erreur > 2 x seuil OU >= 3h consecutives |

## Resultats reels (test set)

- NORMAL  : 70 sequences (80.5%)
- EXTREME : 15 sequences (17.2%)
- ANOMALIE: 2 sequences (2.3%)

Evenement extreme le plus marquant : 09/04/2004 19h00 -> 10/04/2004 11h00
(17 heures consecutives, erreur max = 0.2828)

Voir anomaly_detection_results.png pour les graphiques complets :
- Courbe de loss (train/val)
- Distribution des erreurs de reconstruction
- Serie temporelle des anomalies detectees
- Zoom sur l'evenement extreme
