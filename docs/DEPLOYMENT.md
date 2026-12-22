# Exploitation et expérimentation

## Exécution locale

La commande `python -m findoc.server` ouvre un serveur HTTP mono-utilisateur sur la boucle locale. Le processus lance un worker par défaut. `--workers 2` autorise deux documents en parallèle. Les écritures passent par SQLite en mode WAL. Les jobs interrompus retournent en file au démarrage. Une même empreinte de document et un même mode partagent le traitement. Les décisions de revue utilisent un numéro de version pour éviter les écrasements concurrents.

`FINDOC_HOME` détermine où sont conservés les originaux, le texte OCR, les annotations et les représentations de recherche. Le défaut est `.runtime/app` dans le répertoire de lancement. Dans un projet OneDrive, sélectionner un répertoire personnel hors synchronisation avant d’importer de vrais documents, par exemple `$env:FINDOC_HOME = Join-Path $env:LOCALAPPDATA 'FinDocAI'`. Le chiffrement au repos relève du disque et des droits Windows du compte.

`TESSERACT_CMD` peut désigner le binaire Tesseract. La détection Windows couvre aussi son emplacement standard. Installer les données `fra`, `eng`, `ara` et `osd` pour les langues cibles. La méthode Tesseract utilise OpenCV, les boîtes TSV et des règles de champs. Le classificateur classique de type est un naïf Bayes multinomial entraîné sur un petit lexique annoté. Le texte PDF natif évite l’OCR sur les pages où il est utilisable. Les montants demeurent soumis à revue et les requêtes numériques interrogent uniquement les centimes vérifiés dans SQLite.

## Routage et modèle GPU

Pour essayer le modèle INT8 sur Windows, récupérer `layout-int8.onnx`, `manifest.json` et le dossier `processor/` de l’export du carnet 10. Extraire ces éléments dans un même dossier, puis lancer ces commandes depuis le projet.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[int8]"
.\.venv\Scripts\python.exe -m findoc.model_install "C:\chemin\layout-large-validation"
```

L’installation vérifie les empreintes du graphe et du processeur, exécute une inférence de contrôle, puis configure le modèle secondaire du mode **Haute précision** dans `FINDOC_HOME`. Les champs proposés restent soumis à la revue humaine. Le volet par page affiche les modèles exécutés. Relancer un serveur déjà ouvert avec une version antérieure du code pour charger cette intégration. Une stratégie explicitement fournie via `FINDOC_POLICY` est prioritaire.

`FINDOC_POLICY` désigne un fichier JSON local. Les clés de `modes` sont `fast`, `balanced` et `high`. Chaque mode accepte `ocr` (`paddle` ou Tesseract par défaut), `language` pour Paddle et deux descriptions optionnelles `primary` et `secondary`. Une description comprend `kind` (`layout`, `donut`, `layout-ort`, `layout-int8`), `name` et `path`. Pour les modèles Hugging Face, le chemin désigne le sous-dossier `model/` de l’export validé. Pour ORT, il désigne le dossier 10 contenant le graphe et le processeur. Le secondaire est invoqué lorsque les champs requis ou la confiance calibrée le justifient. Les candidats génératifs sans confirmation OCR des montants sont signalés. Les désaccords sont consignés pour la revue.

Un premier essai avancé sans poids affinés peut utiliser `{"modes":{"high":{"ocr":"paddle","language":"fr"}}}` avec l’environnement Paddle décrit dans OCR_MODELS.md. Le mode rapide évite l’essai de rehaussement de contraste. L’absence d’une calibration retourne une confiance inconnue. Le carnet 09 produit les seuils calculés par champ sur validation. L’absence d’une classe de rejet observable laisse le champ pour revue.

Sur un hôte GPU dédié, installer la version CUDA compatible des dépendances du modèle comme dans le carnet de formation, définir `FINDOC_DEVICE=cuda` et `FINDOC_PADDLE_DEVICE=gpu:0`, puis lancer le même service. L’API accepte `POST /api/documents?name=...&mode=high` avec le fichier en corps brut et retourne un identifiant. `GET /api/documents/<id>` expose la progression et le résultat. Le paramètre de concurrence s’applique au traitement des documents. L’inférence avancée locale est sérialisée pour limiter la mémoire. Le serveur distant doit être derrière un proxy TLS authentifié. Pour une écoute autre que loopback, définir `FINDOC_API_TOKEN` puis envoyer `Authorization: Bearer <token>` pour chaque requête. Restreindre `Host` avec `FINDOC_API_HOST` (nom d’hôte). Le serveur est destiné à un seul espace de données de confiance.

## Recherche et anomalies

La recherche par défaut utilise FTS5/BM25 et cite la page de chaque extrait. Avec `pip install -e ".[retrieval]"`, les variables `FINDOC_EMBEDDING` et `FINDOC_RERANKER` désignent deux **dossiers de modèles locaux**. Pour comparer multilingual E5 et BGE-M3, installer chaque snapshot autorisé dans un dossier identifié par modèle et révision, puis lancer `python -m research.rag_eval queries.jsonl rapport.json` dans chaque configuration et avec BM25 seul. Les préfixes E5 sont activés lorsque le nom du dossier contient `e5`. Le dense et le lexical sont combinés par fusion des rangs, puis le cross-encoder reclasse jusqu’à 20 pages. [Carte multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) · [Carte BGE-M3](https://huggingface.co/BAAI/bge-m3)

Une question de référence a les clés `question`, `citations` (liste de `id`, `page`, `relevance`), et éventuellement `filters`, `expected_answer` ou `accepted_passages`. Les métriques comprennent Recall@K, Precision@K, MRR, nDCG, citations, correspondance numérique et présence d’un passage accepté. Cette dernière mesure est un proxy extractif de fidélité. Les calculs agrégés supportés sont le total et le nombre de factures vérifiées avec filtre de devise, fournisseur ou document via l’API. Les sommes gardent chaque devise distincte.

Dans le carnet 09, `rag_benchmark=True` compare automatiquement BM25, les deux encodeurs et le reranking à partir des pages OCR de validation. Il utilise un index temporaire, des questions de recherche par numéro générées depuis les annotations et des révisions de poids enregistrées dans Drive. Un jeu de questions métier annoté permet ensuite d’évaluer la pertinence sémantique. Pour mesurer le routage réel sur la cohorte, fournir un dictionnaire `routing_policies` associant chaque mode au chemin d’une politique JSON calibrée. Le backend CUDA regroupe les fenêtres d’une page selon `FINDOC_WINDOW_BATCH`.

Définir `FINDOC_ANOMALY_BUNDLE` pour utiliser l’autoencodeur retourné par 07. Les variables incluent l’historique antérieur du fournisseur, le numéro déjà utilisé, la fréquence, la cohérence de date, les champs manquants et les montants. Le rapport indique la principale contribution à l’erreur de reconstruction. Un signal conduit à la revue.

## Suivi, validation et retour arrière

MLflow enregistre les configurations, les métriques et les exports des modèles. Les premiers carnets utilisent `FinDocAI/tracking.sqlite` et `FinDocAI/mlflow-artifacts/`. Dans un environnement d’intégration, configurer `MLFLOW_TRACKING_URI` avec un emplacement accessible aux opérateurs. Le registre associe une version aux artefacts évalués. Le carnet 09 produit `comparison.json` pour la partition indiquée, avec un tableau CSV, un front de Pareto et des erreurs par modèle.

- Valider un dossier retourné avec `python -c "from research.artifacts import validate_bundle; validate_bundle(r'chemin/export')"`. Les sommes de contrôle doivent ensuite être rattachées à l’expérience et à l’évaluation de la même version du dataset.
- `python -m research.registry promote --help` détaille les arguments de promotion explicite. La commande exige le rapport final avec une cohorte réelle, le manifeste de pages, les critères de validation choisis après le baseline et une revue de licence. Pour LayoutLMv3, la carte des poids précise **CC BY-NC-SA 4.0**. [Base](https://huggingface.co/microsoft/layoutlmv3-base) · [Large](https://huggingface.co/microsoft/layoutlmv3-large)
- `python -m research.registry rollback version-<n>.json active.json` réactive une politique antérieure et son alias MLflow. Les originaux restent dans le stockage de modèles. L’état actif est lu à chaque traitement, et le modèle est chargé à la demande.
- `python -m research.operations monitor monitor.json` agrège les états, les latences, les champs manquants et les distributions de confiance. `--reference reference.json` ajoute l’indice de stabilité des populations lorsque des confiances calibrées sont présentes.
- `python -m research.operations export-annotations annotations.jsonl` exporte l’historique des corrections et l’empreinte des pièces. Pour un réentraînement, rattacher chaque version vérifiée à sa page et faire valider les boîtes/mots avant d’en faire des annotations BIO. Regrouper toutes ses variantes dans la même partition.

## PaddleOCR-VL 1.5 sur Windows x64

Le mode optionnel **PaddleOCR-VL 1.5 · local** fonctionne sans Colab. Sur un nouveau poste, lancer depuis la racine du projet `python tools/install_paddle_vl.py`. Cet installateur vérifie les empreintes SHA-256 des deux [fichiers GGUF officiels](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5-GGUF) et de [llama.cpp b13548 pour Vulkan](https://github.com/ggml-org/llama.cpp/releases/tag/b13548), puis installe le moteur dans `.runtime/paddle-vl`. Prévoir environ 2 Go de stockage et un pilote compatible Vulkan. Les poids ne sont pas inclus dans le ZIP Colab.

Actualiser l’interface après installation. Le champ `paddle_vl` de `/api/health` indique la présence du moteur et des deux fichiers aux tailles attendues. Tester l’inférence avec la facture exemple et vérifier la mention du modèle exécuté. Le bouton **Précharger PaddleOCR-VL** initialise le moteur sur une page blanche avant la démonstration. Cette étape est facultative. Le serveur llama.cpp écoute uniquement sur 127.0.0.1 avec une clé éphémère. Il traite une image à la fois et s’arrête après dix minutes d’inactivité. Le champ `paddle_vl_ready` indique que le moteur a terminé sa première inférence. Si l’inférence échoue ou dépasse 210 secondes, le document signale le relais par Tesseract.

Le cache SQLite local conserve la transcription d’une page pour ses pixels orientés, son format et les paramètres de cette version du modèle. L’interface signale une réutilisation. Pour chronométrer une nouvelle lecture, appeler `findoc.pipeline.process(path, "paddle-vl")` sans identifiant de cache. Distinguer le délai de préparation du temps par scan. Les PDF avec texte exploitable utilisent le texte natif.
