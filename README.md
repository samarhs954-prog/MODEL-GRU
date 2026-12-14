# Détection d'intrusion IoT-23 avec un GRU et une blockchain

Projet de détection d'attaques dans le trafic réseau d'objets connectés. Un réseau de neurones **GRU** classe des séquences de flux réseau en *bénin* ou *malveillant*, et les alertes sont enregistrées dans une **blockchain** pour qu'elles ne puissent pas être modifiées sans que cela se voie.

## Résultats (test rapide)

Dataset IoT-23, 500 000 lignes maximum lues, 10 époques, mode binaire.

| Classe | Précision | Rappel | F1 | Séquences |
|---|---|---|---|---|
| Benign | 0,9535 | 0,9894 | 0,9711 | 850 |
| Malicious | 0,9979 | 0,9906 | 0,9943 | 4 377 |

- **Accuracy : 99,04 %** (erreur 0,957 %) sur 5 227 séquences de test
- **41 attaques manquées** (faux négatifs) et **9 fausses alertes** (faux positifs)

| Loss | Accuracy | Matrice de confusion |
|---|---|---|
| ![loss](docs/loss_curve.png) | ![accuracy](docs/accuracy_curve.png) | ![confusion](docs/confusion_matrix.png) |

## Comment ça marche

1. **Données** : les flux d'une même adresse IP source sont regroupés en séquences de 10 flux consécutifs. La classe d'une séquence est celle de son dernier flux (34 843 séquences, 33 variables).
2. **Modèle** : couche linéaire, GRU à 2 couches, normalisation, couche de classification (environ 52 000 paramètres). Les pertes sont pondérées par classe car les données sont déséquilibrées.
3. **Évaluation** : découpage stratifié 70 % / 15 % / 15 % (entraînement, validation, test). La normalisation est calculée sur l'entraînement uniquement.
4. **Blockchain** : chaque bloc contient un lot d'alertes, le hash du bloc précédent et une preuve de travail. L'empreinte SHA-256 du modèle est enregistrée dans la chaîne. Modifier une alerte invalide la chaîne.

## Structure du dépôt

```
train_iot23.py            entraînement et évaluation
src/data_iot23.py         lecture et préparation des données
src/model/gru_classifier.py   modèle GRU
src/blockchain.py         blockchain (blocs, preuve de travail, vérification)
notebooks/                notebook avec interface à boutons, cellule de dashboard
docs/                     graphiques des résultats
make_synthetic_iot23.py   génère de fausses données pour tester rapidement
```

## Utilisation

```bash
pip install -r requirements.txt
python train_iot23.py --data chemin/vers/iot23 --max-rows 500000 --epochs 10
python train_iot23.py --data chemin/vers/iot23 --multiclass   # types d'attaques
```

Test rapide sans le dataset :

```bash
python make_synthetic_iot23.py
python train_iot23.py --data data/synthetic --epochs 5
```

Le projet a été exécuté sur Kaggle. Le notebook `notebooks/GRU_IoT23_interface.ipynb` prépare tout automatiquement et affiche une interface à boutons.

## Limites

- Les séquences d'entraînement et de test viennent des mêmes fichiers et des mêmes adresses IP, et beaucoup de flux d'attaque se ressemblent : le score est probablement **optimiste**. Une évaluation plus stricte entraînerait sur certains fichiers et testerait sur d'autres.
- Seules les premières lignes de chaque fichier sont lues, pour limiter la mémoire.
- La blockchain est **locale** (une seule machine). Une version distribuée avec plusieurs nœuds serait nécessaire en production.

## Données

Dataset **IoT-23** (Stratosphere Laboratory), utilisé via sa version Kaggle : https://www.kaggle.com/datasets/surajsooraj26/iot-23

Le dataset n'est pas inclus dans ce dépôt (environ 9 Go).
