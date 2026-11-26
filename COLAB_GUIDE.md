# Transfert Google Colab Pro

## Première exécution

1. Dans Google Drive, créer `Mon Drive/FinDocAI`. Y importer **`notebooks/colab/findoc-source.zip`**. Le ZIP contient le code et la configuration d’installation de chaque carnet. Importer une fois les carnets de cette version. Pour les corrections compatibles, remplacer seulement le ZIP, puis relancer le carnet à partir de sa cellule de configuration. Garder les mêmes identifiants pour reprendre. Le carnet affiche le SHA-256 chargé. `CONFIG['source_sha256']` permet d’épingler une version pour une expérience.
2. Ouvrir Google Colab, puis **Fichier → Importer le notebook**. Choisir `00_gpu_environment_validation.ipynb` dans `notebooks/colab/`.
3. Dans **Exécution → Modifier le type d’exécution**, choisir Python 3 et **GPU A100** si disponible. T4 ou L4 conviennent aux essais plus petits. Le carnet 01 peut tourner sur CPU. Les carnets Paddle GPU utilisent des roues CUDA 12.6, les carnets PyTorch des roues CUDA 12.4. Vérifier le pilote affiché par `nvidia-smi`.
4. Cliquer sur **Exécution → Tout exécuter** et autoriser le montage Drive dans le compte souhaité. Le runtime doit pouvoir télécharger les paquets et les poids publics. Le premier carnet mesure une passe avant/arrière et écrit `00/result.json` et `00/figure.png`.
5. Télécharger le carnet avec ses sorties via **Fichier → Télécharger → Télécharger le fichier .ipynb**. Renvoyer le carnet exécuté et les fichiers indiqués ci-dessous. En cas d’échec, conserver les sorties et renvoyer le carnet tel quel.

Chaque notebook installe son environnement Python 3.11 isolé. Le code partagé est extrait dans `/content`. Les étapes suivantes retrouvent leurs entrées dans Drive après chaque changement de runtime. Garder le même `DATASET` et le même `RUN_ID` pour une série comparable. Un changement d’expérience ou de corpus demande un nouvel identifiant.

## Dossiers persistants

Les chemins du tableau sont relatifs à `Mon Drive/FinDocAI/experiments/<DATASET>/<RUN_ID>/`. Avec les réglages livrés, il s’agit de `experiments/ma-cord-v1/comparaison-v1/`. Les jeux de données sont conservés dans `datasets/<DATASET>/`. Les téléchargements et générations réutilisables sont dans `sources/`.

| Carnet et matériel | Prérequis et configuration de la première cellule | Sorties à renvoyer avec le .ipynb exécuté |
| --- | --- | --- |
| 00 · environnement, A100 | ZIP source uniquement. Conserver les réglages initiaux. | `00/result.json`, `00/figure.png` |
| 01 · dataset, CPU ou GPU | ZIP source. CORD v2 téléchargé par défaut. `count=500` pour déboguer, puis 5 000 ou 20 000 dans une nouvelle version si l’expérience le justifie. `arabic=True` active une cohorte arabe. SROIE et FUNSD sont facultatifs. Indiquer les chemins des copies locales autorisées et les CSV de regroupement le cas échéant. | `01/result.json`, `datasets/<DATASET>/{pages.jsonl,provenance.json,version.json,near-review.csv}`. Garder le dossier complet avec les images pour l’intégration finale. |
| 02 · OCR, A100 | 01 terminé. Garder `split='validation'`. `engines` choisit Tesseract, Paddle et PP-StructureV3. Un essai par moteur précède le lot complet. | `02/result.json` et `ocr/<moteur>/validation.jsonl`, `validation.metrics.json` pour chaque moteur. |
| 03 · LayoutLMv3 Base, A100 | 01 et cache OCR de 02. Choisir `regime='mixed'`, `'synthetic'` ou `'real'`. Après 06, `use_hpo=True` reprend les paramètres du modèle correspondant. | Dossier entier `models/<regime>/layout-base/export/` et `03/result.json`. |
| 04 · LayoutLMv3 Large, A100 | Même corpus et même OCR que 03. L’essai mémoire adapte le micro-lot et l’accumulation. | `models/<regime>/layout-large/export/` et `04/result.json`. |
| 05 · Donut, A100 | 01 terminé. Les champs annotés forment la séquence JSON cible. | `models/<regime>/donut/export/` et `05/result.json`. |
| 06 · Optuna, A100 | 01, et 02 pour LayoutLM. Régler `hpo_model`, `trials`, `trial_pages`, `budget_minutes`. Exécuter ce carnet avant le plein entraînement si un ajustement est prévu. | `06/result.json`, le JSON `best-*.json` correspondant et `06/trials.sqlite`. Les exports et points de reprise des essais restent sur Drive. |
| 07 · anomalies, CPU ou A100 | 01 terminé avec des exemples normaux et anormaux en validation. `epochs` fixe le maximum. | `07/anomaly/export/` et `07/result.json`. |
| 08 · PaddleOCR-VL, A100 | 01 terminé. Ouvrir un runtime distinct des carnets PyTorch. Prévoir le téléchargement des poids d’analyse et de reconnaissance. | `08/result.json` et `ocr/vlm/validation.jsonl`, `validation.metrics.json`. |
| 09 · comparaison, A100 pour l’inférence finale | 02 et modèles choisis en 03–05. Configurer `compare_engines`, `compare_models`, `compare_regimes`. Inclure `vlm` seulement après 08. | `09/validation/`, `09/calibration.json`, `09/result.json`. Après gel, renvoyer aussi `09/test/` et les prédictions `09/*-test.jsonl`. |
| 10 · optimisation, runtime CPU ou A100 | 09 terminé. Par défaut, le carnet choisit le modèle LayoutLMv3 au meilleur micro-F1 des champs sur validation dans le régime choisi. En cas d’égalité, Base est prioritaire. `selected_model` permet de choisir manuellement. Les mesures ONNX se font sur CPU. | `10/<modèle>-<partition>/` et `10/result.json`. Conserver le modèle PyTorch original. |

Les dossiers `export/` incluent les meilleurs poids, la configuration, les préprocesseurs applicables, le jeu de labels, l’historique, les versions, la courbe de perte, des prédictions, les erreurs, la carte du modèle et le manifeste des sommes de contrôle. Les poids, l’état optimiseur et le planificateur pour la reprise restent dans `checkpoints/` à côté de l’export. Les fichiers scikit-learn de 07 utilisent joblib et doivent provenir de votre propre exécution. L’inférence locale du réseau utilise safetensors.

## Ordre expérimental

- Exécuter **00 → 01 → 02**. Examiner séparément les résultats CORD et synthétiques, les anomalies d’ordre de lecture et les quasi-doublons mis en quarantaine par l’audit. Les variantes d’un document restent dans sa partition.
- Exécuter **06**, si souhaité, puis **03, 04 et 05**. Pour comparer les trois régimes, relancer ces trois carnets avec les valeurs de `regime` correspondantes. La validation et le test restent identiques. Un régime réel exige des sources réelles annotées pour la tâche.
- Exécuter **07** pour les anomalies et **08** pour la lecture VLM. Les expériences sont indépendantes des entraînements LayoutLM/Donut.
- Exécuter **09 sur validation**. Examiner la précision numérique, le micro-F1, les valeurs absentes, les sorties inventées, la performance par langue et le front précision–latence. Documenter le candidat retenu, les critères numériques d’acceptation et les licences pour l’usage visé.
- Effectuer **10 sur validation** pour examiner ONNX et INT8 du candidat LayoutLM. Refaire les mesures CPU sur le PC cible. La distillation serait une expérience ultérieure justifiée par un écart mesuré de mémoire ou de latence.
- Une fois la configuration gelée, exécuter **02** et éventuellement **08** avec `split='test', final_frozen=True` pour les seuls moteurs retenus. Exécuter **09** puis, pour les variantes retenues, **10** sur ce même test. Cette étape réutilise les poids existants. Le code de recherche d’hyperparamètres ne lit que train et validation.
- Si un runtime expire, remonter Drive et relancer le **même notebook avec la même configuration**. Les checkpoints et exports intègres sont réutilisés. Les benchmarks OCR achevés sont réutilisés après vérification. Les fichiers partiels créés par cette version reprennent à la dernière page complète compatible.

## Retour et intégration

Pour le premier retour, joindre seulement **le 00 exécuté, son result.json et le 01 exécuté avec son rapport** si ce dernier est prêt. Pour un modèle, renvoyer le dossier `export/` complet, compressé si pratique, et l’identifiant de version du jeu. Pour le test final local, fournir le même corpus autorisé avec ses images, ou son chemin local et les rapports d’intégrité. Les opérations de validation, d’intégration et de promotion reviennent à Codex. Aucun partage Drive public n’est requis.

### En cas de CalledProcessError dans 02

Remplacer le ZIP dans FinDocAI et ouvrir le carnet mis à jour s’il utilise encore un SHA-256 fixe. Garder DATASET et RUN_ID de la tentative précédente. Exécuter les cellules dans l’ordre. Le benchmark écrit son journal dans `experiments/<DATASET>/<RUN_ID>/02/execution.log`. En cas de nouvel arrêt, joindre ce fichier et le carnet exécuté.
