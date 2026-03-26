# 🏆 Data Battle IA PAU 2026 – Météorage

## 👥 Équipe

- Nom de l'équipe : Les Blobs
- Membres :
  - Thomas GIROTTI
  - Lilian DELÉTOILE
  - Hugo SCHEMANN
  - Pablo BERECOECHEA

## 🎯 Problématique

Les aéroports émettent des alertes foudre lorsqu'une activité orageuse est détectée à proximité. Ces alertes entraînent l'arrêt des opérations au sol (ravitaillement, chargement, etc.), engendrant des retards coûteux. Le problème : les alertes sont souvent maintenues bien après la fin réelle de l'orage, par excès de précaution.

L'objectif est de prédire, à chaque nouvel éclair, si celui-ci est le dernier éclair nuage-sol de l'alerte. Il faut donc qu'on arrive à anticiper la fin de l'orage avant qu'elle ne survienne réellement.

## 💡 Solution proposée

Nous avons développé deux modèles entraînés sur des séquences d'éclairs historiques (2019–2022) autour de plusieurs aéroports français :

- **LSTM unidirectionnel** : réseau de neurones récurrent qui traite chaque éclair en n'utilisant que l'historique passé. Optimisé via Optuna (framework de recherche d'hyperparamètres). Prédit directement la probabilité que l'éclair courant soit le dernier.

- **GBR + KMeans** : Gradient Boosting Regression qui prédit le temps restant avant la fin de l'alerte (`log(remaining_min)`), converti en probabilité via `1 / (1 + remaining_min)`. Un clustering KMeans (3 clusters) identifie le profil de l'orage (intensité, étendue spatiale, type d'éclairs).

Les deux modèles exploitent des features temporelles et spatiales calculées à chaque éclair : fenêtres glissantes, tendance d'amplitude, taux de frappes sur 5 minutes, accélération du rythme d'éclairs, etc.

Une interface web permet de tester les modèles en uploadant un dataset CSV ou en simulant une session éclair par éclair.

## ⚙️ Stack technique

- Langages : Python 3.11+
- Frameworks : PyTorch, scikit-learn, Flask
- Outils : Optuna (HPO), pandas, NumPy, pyarrow
- IA : LSTM (PyTorch), HistGradientBoostingRegressor + KMeans (scikit-learn)

## 🚀 Installation

### Prérequis

- Python 3.11 ou supérieur
- pip

### Installation

```bash
pip install -r requirements.txt
```

### Entraînement des modèles

Les poids des modèles sont déjà fournis dans le dossier `models/`, mais vous pouvez les réentraîner à partir des données brutes en exécutant :

```bash
python src/preprocessing.py
python src/train_dl.py
python src/train_gbr.py
```

## 🚀 Exécution

### Lancement de l'interface web

L'interface web permet de tester les modèles en uploadant un dataset ou en simulant une session d'orage éclair par éclair. Pour la lancer, exécutez :

```bash
python src/app.py
```

Et ouvrez [http://localhost:5000](http://localhost:5000) dans un navigateur.

- **Onglet Dataset** : uploader un fichier CSV et visualiser les métriques globales et par aéroport
- **Onglet Manuel** : simuler une session d'orage éclair par éclair et observer l'évolution de la probabilité de fin en temps réel
