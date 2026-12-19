# FinDoc AI — Résumé du projet et préparation à la soutenance

FinDoc AI transforme des factures, reçus et états financiers en données consultables. L’utilisateur importe un PDF ou une image, compare les résultats à l’original et peut interroger le document. L’application calcule les montants manquants quand les données le permettent et signale les écarts à vérifier.

## Pourquoi avoir choisi LayoutLMv3 Large alors que PaddleOCR a obtenu un meilleur score ?

### Réponse courte à donner au jury

> Sur notre jeu de validation, PaddleOCR associé à nos règles d’extraction obtient le meilleur micro-F1, avec 90,16 %. Nous avons choisi LayoutLMv3 Large comme modèle complémentaire pour étudier comment le texte, l’image et la position des mots permettent d’identifier les champs d’une facture. Nous l’avons adapté à nos neuf champs et déployé sur CPU. La quantification INT8 a réduit sa latence médiane de 39 % avec une baisse de 0,05 point de micro-F1. Pour décider si ce modèle améliore le système complet, il reste à comparer les deux approches et leur combinaison sur le jeu de test réservé.

### Ce que montrent les expériences

| Question | Réponse défendable |
|---|---|
| Qui obtient le meilleur score global d’extraction ? | PaddleOCR suivi des règles d’extraction. Si le micro-F1 de validation était notre seul critère, ce serait le choix à privilégier. |
| Pourquoi le score de PaddleOCR est-il comparable ? | Le benchmark mesure les **champs extraits**. Après la reconnaissance du texte, le code applique les règles de FinDoc AI pour obtenir les champs. Le score de 90,16 % porte donc sur cette chaîne complète. |
| Pourquoi essayer LayoutLMv3 ? | Il apprend à attribuer un rôle aux mots selon leur contexte et leur emplacement. Sur une facture, deux noms d’entreprises peuvent correspondre au fournisseur et au client. Leur position peut aider à les distinguer. |
| Pourquoi la version Large ? | Le carnet 10 propose une sélection entre **Base et Large** selon le micro-F1 de validation, avec un choix manuel possible. Le manifeste confirme que Large a été exporté. Pour affirmer qu’il a dépassé Base, il faut présenter les deux scores du rapport 09. |
| Qu’a-t-on prouvé avec INT8 ? | Sur le CPU de Colab, la version quantifiée de LayoutLMv3 Large est plus rapide que sa version PyTorch. Ce test ne mesure pas sa vitesse relative à PaddleOCR. |

**Exemple à montrer.** Importer la [facture basse résolution](findoc/static/facture-demo-basse-resolution.jpg) en modes Équilibré puis Haute précision. Lors de l’essai local, le modèle INT8 a récupéré le client « Coop Rabat », omis par Tesseract et les règles. Le total avait encore besoin d’une correction. Cet exemple illustre une contribution possible du modèle sur une facture précise. La comparaison avec PaddleOCR repose sur le benchmark.

## Comment fonctionne l’application ?

1. **Lecture.** FinDoc AI récupère le texte natif des PDF exploitables. Pour les scans et les photos, il prépare l’image avec OpenCV et utilise Tesseract pour lire les mots et leurs coordonnées.
2. **Extraction.** Les règles identifient les champs. En mode Haute précision, LayoutLMv3 Large INT8 peut intervenir en seconde passe sur les factures. Pour les états financiers, le système reconstruit les lignes, colonnes, périodes et unités à partir de la disposition de la page.
3. **Calcul et contrôle.** Deux lignes « Prix 200 » et « Prix 100 » donnent un total proposé de 300 si les prix sont comparables et sans ajustement ambigu. Sur les tableaux compatibles, le système additionne les montants HT et calcule la TVA par ligne. Les corrections automatiques affichent la valeur d’origine.
4. **Complétion.** Sur demande, GPT-OSS 20B via Groq cherche les champs manquants dans des extraits du texte. FinDoc AI vérifie les valeurs proposées dans la source et effectue les calculs localement.
5. **Assistant.** L’utilisateur sélectionne un document, consulte les pages citées et peut comparer des exercices, calculer une marge nette ou vérifier l’équilibre du bilan. Les sommes globales de factures utilisent les montants vérifiés.

## Comment avons-nous entraîné les modèles ?

Nous avons utilisé le **transfert d’apprentissage** sur Google Colab avec PyTorch et Hugging Face Transformers. Le projet prévoit un GPU A100 pour les entraînements lourds. Le point de départ de la version Large est le modèle préentraîné `microsoft/layoutlmv3-large`.

- **Données.** Le régime mixte combine des factures synthétiques marocaines et des documents publics, notamment des reçus CORD v2. Les données sont réparties entre entraînement, validation et test.
- **Apprentissage supervisé.** Pour chaque page, le modèle reçoit l’image, les mots et leurs coordonnées. Les annotations indiquent le début et la suite de chaque champ, ainsi que les mots hors champ. Le modèle apprend à attribuer ces étiquettes aux mots.
- **Neuf champs ciblés.** Fournisseur, client, numéro de facture, date, devise, montant HT, TVA, total TTC et conditions de paiement.
- **Configuration du carnet 04.** Optimiseur AdamW, taux d’apprentissage initial de 0,00003, lot effectif de 32, maximum de 10 époques, arrêt anticipé après deux évaluations sans amélioration et graine 41. Le meilleur point de contrôle est sélectionné selon la perte de validation.
- **Déploiement.** Export ONNX, quantification dynamique INT8 et exécution locale avec ONNX Runtime. Le [fichier du modèle installé](.runtime/app/models/layout-large-int8-15b46a53f6a9/layout-int8.onnx) et la [configuration locale](.runtime/app/model-policy.json) se trouvent sur le poste de démonstration.

## Résultats de validation

| Système évalué | Indicateur | Résultat |
|---|---|---:|
| PaddleOCR + règles | Micro-F1 des champs | **90,16 %** |
| LayoutLMv3 Large PyTorch | Micro-F1 des champs | 76,77 % |
| LayoutLMv3 Large INT8 | Micro-F1 des champs | 76,72 % |
| Donut | Exactitude numérique | **88,79 %** |
| PaddleOCR-VL | Exactitude numérique | 70,55 % |

Le **micro-F1** combine précision et rappel en regroupant les décisions sur les champs. L’**exactitude numérique** mesure la justesse des valeurs numériques. Ces indicateurs répondent à des questions différentes.

La latence médiane de LayoutLMv3 Large passe de **2,00 s à 1,22 s par page** sur CPU dans Colab, soit 0,78 s économisée par page. L’écart de micro-F1 entre PaddleOCR avec règles et LayoutLMv3 Large INT8 est de **13,44 points** en faveur de PaddleOCR avec règles.

L’[évaluation locale du mode Haute précision](reports/local-test/README.md) sur 230 pages de test reconstituées donne **88,00 % de micro-F1**, avec 95,53 % sur 130 pages synthétiques et 32,97 % sur 100 reçus CORD. L’exactitude numérique globale atteint 64,49 %. Le manifeste complet de Colab reste à comparer pour confirmer l’identité exacte de la partition. [Suivi des expériences](PROGRESS.md) · [Rapport 09](https://drive.google.com/file/d/1QEHQfK3gYKp6xWuMYNpxXZm-CReqSyGZ/view) · [Rapport 10](https://drive.google.com/file/d/1Sj1JzcTJGcaC-7mfLeONG46DfYA3mAY_/view)

## Où se trouve le code ?

Les notebooks lancent les expériences. Les modules Python contiennent le code réutilisable.

| Notebooks Colab | Rôle et implémentation |
|---|---|
| [00_gpu_environment_validation.ipynb](notebooks/colab/00_gpu_environment_validation.ipynb) | Vérification du GPU et orchestration dans [colab_tasks.py](research/colab_tasks.py) |
| [01_dataset_preparation_and_validation.ipynb](notebooks/colab/01_dataset_preparation_and_validation.ipynb) | Génération, import et assemblage dans [data.py](research/data.py), [public_data.py](research/public_data.py) et [assemble.py](research/assemble.py) |
| [02_advanced_ocr_benchmark.ipynb](notebooks/colab/02_advanced_ocr_benchmark.ipynb) | Comparaison OCR dans [ocr_experiment.py](research/ocr_experiment.py) |
| [03_layoutlmv3_base_training.ipynb](notebooks/colab/03_layoutlmv3_base_training.ipynb) et [04_layoutlmv3_large_training.ipynb](notebooks/colab/04_layoutlmv3_large_training.ipynb) | Adaptation de LayoutLMv3 dans [training.py](research/training.py) |
| [05_donut_finetuning.ipynb](notebooks/colab/05_donut_finetuning.ipynb) | Apprentissage de la génération de champs JSON à partir d’une image dans [training.py](research/training.py) |
| [06_hyperparameter_optimization.ipynb](notebooks/colab/06_hyperparameter_optimization.ipynb) | Recherche d’hyperparamètres avec Optuna dans [colab_tasks.py](research/colab_tasks.py) |
| [07_anomaly_autoencoder_training.ipynb](notebooks/colab/07_anomaly_autoencoder_training.ipynb) | Expérimentation d’un autoencodeur de détection d’anomalies dans [anomaly.py](research/anomaly.py) |
| [08_multimodal_vlm_experiment.ipynb](notebooks/colab/08_multimodal_vlm_experiment.ipynb) | Évaluation de PaddleOCR-VL dans [paddle_models.py](research/paddle_models.py) |
| [09_model_comparison_and_evaluation.ipynb](notebooks/colab/09_model_comparison_and_evaluation.ipynb) | Comparaison des métriques dans [evaluate.py](research/evaluate.py) |
| [10_model_export_and_optimization.ipynb](notebooks/colab/10_model_export_and_optimization.ipynb) | Export ONNX et quantification INT8 dans [optimize.py](research/optimize.py) |

| Fonction de l’application | Fichiers |
|---|---|
| Traitement des PDF, OCR et inférence | [pipeline.py](findoc/pipeline.py), [ocr.py](findoc/ocr.py), [models.py](findoc/models.py) |
| Extraction, validation, calculs et Groq | [core.py](findoc/core.py), [invoice_completion.py](findoc/invoice_completion.py), [risk.py](findoc/risk.py) |
| Tableaux financiers, ratios et assistant | [statements.py](findoc/statements.py), [statement_qa.py](findoc/statement_qa.py), [retrieval.py](findoc/retrieval.py) |
| API et stockage SQLite | [server.py](findoc/server.py), [store.py](findoc/store.py) |
| Interface web | [index.html](findoc/static/index.html), [app.js](findoc/static/app.js), [styles.css](findoc/static/styles.css) |
| Tests de fonctionnement | [test_workbench.py](tests/test_workbench.py) |

## Améliorations et protocole de validation

| Priorité | Objectif | Comment mesurer son intérêt |
|---|---|---|
| 1 | Comparer sur les mêmes pages PaddleOCR + règles, Tesseract + règles et chaque chaîne avec LayoutLMv3 en seconde passe. Choisir la stratégie sur validation, puis figer la configuration avant le test final. | Micro-F1 par champ, exactitude du TTC et de la TVA, temps par page et taux de corrections manuelles. Publier séparément les résultats sur documents réels et synthétiques. |
| 2 | Utiliser les désaccords entre modèles et les contrôles comptables pour cibler les champs à revoir. | Nombre de champs corrigés par facture et proportion d’erreurs qui passent sans alerte. |
| 3 | Regrouper les photos des pages d’une même facture à partir du numéro, du fournisseur et de la pagination. | Taux de regroupement correct, pages manquantes détectées et doublons évités. |
| 4 | Enrichir les données avec des factures marocaines anonymisées en français et en arabe, avec des formats et qualités de scan variés. | Exactitude par langue, qualité d’image et fournisseur inédit. |
| 5 | Surligner la zone source de chaque valeur et afficher le détail des calculs ligne par ligne. | Temps moyen nécessaire pour comprendre et corriger un écart. |

### Résultats locaux sur CPU

Le [script de comparaison](research/compare_local.py) applique les mêmes règles aux 12 premières pages synthétiques anglophones de validation. Le [rapport](reports/local-hybrid/comparison.json) contient les identifiants et les scores par champ.

| Chaîne | Micro-F1 | Exactitude numérique | Temps médian par page |
|---|---:|---:|---:|
| Tesseract | 96,13 % | 95,24 % | 1,76 s |
| Tesseract + LayoutLMv3 Large INT8 | 98,92 % | 95,24 % | 2,63 s |
| PP-OCRv4 via RapidOCR | 64,48 % | 95,24 % | 3,21 s |
| PP-OCRv4 + LayoutLMv3 Large INT8 | 73,74 % | 100 % | 3,66 s |

**À dire au jury.** Sur ces pages, la seconde lecture avec LayoutLMv3 améliore le micro-F1 de Tesseract de 2,79 points pour environ 0,88 seconde supplémentaire par page. L’exactitude numérique reste identique. Cela justifie de proposer cette seconde lecture en option. L’échantillon est trop petit pour généraliser aux factures marocaines. PP-OCRv4 seul est passé de 65,22 % à 64,48 % de micro-F1 entre deux essais. Le notebook 09 utilisait PP-OCRv5 sur un autre ensemble, ses scores ne sont donc pas directement comparables.

### Démonstration sans Colab

1. Actualiser l’application. Sélectionner **Équilibré** et importer [la deuxième photo](.runtime/synthetic-500/images/ma-41-000036-2.jpg) puis [la première](.runtime/synthetic-500/images/ma-41-000036-1.jpg). Laisser les deux pages en attente de validation. Lorsque le fournisseur, le numéro et la pagination concordent, le serveur reconstitue un PDF ordonné. Le TTC attendu est de 46 697,26 MAD.
2. Cliquer sur un champ localisé pour surligner sa source. Ouvrir **Détail du calcul** lorsque des lignes de prix ont servi au calcul. Une valeur ambiguë peut rester sans surlignage.
3. Choisir **Haute précision** ou **PP-OCR + LayoutLMv3** pour comparer les propositions en cas de désaccord. Les contrôles arithmétiques peuvent départager des montants. Les alternatives restent consultables lorsque la décision nécessite une vérification.

### Données publiques préparées

Le [script d’indexation](research/public_invoices.py) a créé un [inventaire local](.runtime/public-invoices/inventory.json). Le fichier marocain de [xdata_invoices](https://huggingface.co/datasets/ilhamxx/xdata_invoices) contient 175 images, dont 150 uniques. Sa licence et l’anonymisation restent à confirmer. Les originaux restent isolés et ne doivent pas servir à la démonstration. Les 840 images de [Arabic OCR Invoices Only](https://www.kaggle.com/datasets/ahmad14abboud/arabic-ocr-invoices-only) fournissent 22 528 zones de texte. Leur origine marocaine n’est pas établie. Ces zones ne donnent pas les neuf champs attendus par le modèle.

Ces données sont exclues de l’entraînement. Avant une nouvelle adaptation, vérifier les droits, anonymiser, annoter les champs et séparer les fournisseurs entre les jeux. Le modèle actuellement déployé reste celui du notebook 10.
