# FinDoc AI — Résumé du projet et préparation à la soutenance

FinDoc AI transforme des factures, reçus et états financiers en données consultables. L’utilisateur importe un PDF ou une image, compare les résultats à l’original et peut interroger le document. L’application calcule les montants manquants quand les données le permettent et signale les écarts à vérifier.

## Graphiques pour la soutenance

[Diaporama consultable hors ligne](notebooks/soutenance/visite.html) · [Index des notebooks](notebooks/soutenance/README.md) · [Courbes et matrice de LayoutLMv3 Large](notebooks/soutenance/04_layoutlmv3_large.ipynb)

## Pourquoi avoir choisi LayoutLMv3 Large alors que PaddleOCR a obtenu un meilleur score ?

### Réponse courte à donner au jury

> Parmi les six méthodes du rapport 09, PP-OCRv5 associé à nos règles obtient le meilleur micro-F1, avec 90,16 %. La comparaison élargie à PaddleOCR-VL donne 94,13 % pour ce dernier en réévaluant ses prédictions avec la même métrique. Nous avons choisi LayoutLMv3 Large comme modèle complémentaire pour étudier comment le texte, l’image et la position des mots permettent d’identifier les champs d’une facture. Nous l’avons adapté à nos neuf champs et déployé sur CPU. La quantification INT8 a réduit sa latence médiane de 39 % avec une baisse de 0,05 point de micro-F1. Pour décider si ce modèle améliore le système complet, il reste à comparer les deux approches et leur combinaison sur le jeu de test réservé.

### Ce que montrent les expériences

| Question | Réponse défendable |
|---|---|
| Qui obtient le meilleur score global d’extraction ? | PP-OCRv5 dans le rapport 09 et PaddleOCR-VL dans la comparaison élargie. La médiane de PaddleOCR-VL atteint 7,57 secondes par page dans son environnement de mesure. |
| Pourquoi le score de PaddleOCR est-il comparable ? | Le benchmark mesure les **champs extraits**. Après la reconnaissance du texte, le code applique les règles de FinDoc AI pour obtenir les champs. Le score de 90,16 % porte donc sur cette chaîne complète. |
| Pourquoi essayer LayoutLMv3 ? | Il apprend à attribuer un rôle aux mots selon leur contexte et leur emplacement. Sur une facture, deux noms d’entreprises peuvent correspondre au fournisseur et au client. Leur position peut aider à les distinguer. |
| Pourquoi la version Large ? | Le carnet 10 propose une sélection entre **Base et Large** selon le micro-F1 de validation, avec un choix manuel possible. Le manifeste confirme que Large a été exporté. Large atteint 76,77 % contre 74,16 % pour Base sur la validation du rapport 09. |
| Qu’a-t-on prouvé avec INT8 ? | Sur le CPU de Colab, la version quantifiée de LayoutLMv3 Large est plus rapide que sa version PyTorch. Ce test ne mesure pas sa vitesse relative à PaddleOCR. |

**Exemple à montrer.** Importer la [facture basse résolution](findoc/static/facture-demo-basse-resolution.jpg) en modes Équilibré puis Haute précision. Lors de l’essai local, le modèle INT8 a récupéré le client « Coop Rabat », omis par Tesseract et les règles. Le total avait encore besoin d’une correction. Cet exemple illustre une contribution possible du modèle sur une facture précise. La comparaison avec PaddleOCR repose sur le benchmark.

## Comment fonctionne l’application ?

1. **Lecture.** FinDoc AI récupère le texte natif des PDF exploitables. Pour les scans et les photos, il prépare l’image avec OpenCV et utilise Tesseract pour lire les mots et leurs coordonnées.
2. **Extraction.** Les règles identifient les champs. En mode Haute précision, LayoutLMv3 Large INT8 peut intervenir en seconde passe sur les factures. Pour les états financiers, le système reconstruit les lignes, colonnes, périodes et unités à partir de la disposition de la page.
3. **Calcul et contrôle.** Deux lignes « Prix 200 » et « Prix 100 » donnent un total proposé de 300 si les prix sont comparables et sans ajustement ambigu. Sur les tableaux compatibles, le système additionne les montants HT et calcule la TVA par ligne. Les corrections automatiques affichent la valeur d’origine.
4. **Complétion.** Sur demande, GPT-OSS 20B via Groq cherche les champs manquants dans des extraits du texte. FinDoc AI vérifie les valeurs proposées dans la source et effectue les calculs localement.
5. **Assistant.** L’utilisateur sélectionne un document, consulte les pages citées et peut comparer des exercices, calculer une marge nette ou vérifier l’équilibre du bilan. Les sommes globales de factures utilisent les montants vérifiés.

### Démonstration de PaddleOCR-VL sur le PC

Sélectionner **PaddleOCR-VL 1.5 · local**, cliquer sur **Précharger PaddleOCR-VL**, attendre la confirmation puis choisir **Essayer une facture exemple**. Ouvrir **Texte source** pour comparer les lectures. Le [module local](findoc/paddle_vl.py) utilise [les poids GGUF de PaddlePaddle](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5-GGUF) et llama.cpp en mode hors ligne. Tesseract fournit les positions des mots et complète les champs absents. Les règles de [pipeline.py](findoc/pipeline.py) comparent les valeurs et vérifient les montants. Les PDF au texte exploitable gardent leur lecture directe.

> Sur la facture de démonstration MA-41-000068, les neuf champs correspondent aux annotations, dont le TTC de 32 779,24 MAD. Avec la GTX 1650 Max-Q, le traitement est passé de 83,18 s avec chargement à 13,47 s après préchargement. La transcription est identique. Le préchargement prend environ 72 s et se partage entre les scans. Sur la deuxième facture basse résolution MA-41-000033, le traitement a pris 6,50 s avec neuf champs corrects. Ces deux mesures excluent la réutilisation de transcriptions en cache et ne suffisent pas à généraliser les performances. Le micro-F1 de 94,13 % concerne la chaîne Colab du carnet 08, qui utilisait une autre configuration avec détection de mise en page.

## Comment avons-nous traité les données ?

**Augmentation hors ligne.** Dans [research/data.py](research/data.py), la fonction `invoice()` utilise Pillow et NumPy pour simuler les conditions de prise de vue. Pour chaque page synthétique, un tirage reproductible conserve l’image propre ou applique une dégradation parmi cinq possibles. La rotation de 90° est une transformation géométrique et entraîne aussi la rotation des boîtes des mots. Les autres variantes simulent une ombre, un flou gaussien, une résolution divisée par deux ou une forte compression JPEG. Le générateur crée une seule version par page.

**Répartition des données.** Le générateur sépare les 12 familles de factures synthétiques en 8 pour l’entraînement, 2 pour la validation et 2 pour le test. [research/assemble.py](research/assemble.py) contrôle les doublons et rapproche les images similaires pour limiter les fuites entre partitions. Sur 813 pages synthétiques locales, 17 ont été mises en attente de vérification.

| Corpus | Entraînement | Validation | Test |
|---|---:|---:|---:|
| Synthétique local après contrôle, 796 pages | 541 (67,96 %) | 125 (15,70 %) | 130 (16,33 %) |
| CORD v2 avant contrôle, 1 000 reçus | 800 (80 %) | 100 (10 %) | 100 (10 %) |

Le [manifeste Colab](https://drive.google.com/file/d/1ZplyiRw5N0CBeRTZqsPZMrHmNCim27AK/view) confirme les effectifs du **jeu mixte après contrôle**. La répartition synthétique locale ci-dessus diffère de celle de Colab.

| Pages Colab | Entraînement | Validation | Test |
|---|---:|---:|---:|
| Synthétiques | 547 | 131 | 130 |
| CORD | 771 | 99 | 100 |
| **Total sur 1 778** | **1 318 (74,13 %)** | **230 (12,94 %)** | **230 (12,94 %)** |

**Préparation du modèle.** [research/public_data.py](research/public_data.py) importe les annotations CORD. [findoc/ocr.py](findoc/ocr.py) corrige l’orientation et teste une amélioration du contraste par CLAHE si nécessaire. [research/training.py](research/training.py) prépare les images, les mots et leurs coordonnées normalisées de 0 à 1 000. Les étiquettes BIO indiquent le début, la suite ou l’extérieur d’un champ.

### À dire devant le jury

> Nous avons simulé des défauts de prise de vue dès la génération des factures pour exposer le modèle à des images de qualité variable. Par exemple, quand on tourne une page, on tourne aussi les coordonnées des mots pour garder les annotations alignées. Nous avons séparé les factures par famille pour tester le modèle sur des mises en page inédites. Sur Colab, nous avions 1 778 pages après contrôle, soit environ 74 % pour l’entraînement, 13 % pour la validation et 13 % pour le test.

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
| PaddleOCR-VL + règles | Micro-F1 recalculé sur les prédictions du 08 | 94,13 % |
| LayoutLMv3 Base | Micro-F1 des champs | 74,16 % |
| LayoutLMv3 Large PyTorch | Micro-F1 des champs | 76,77 % |
| LayoutLMv3 Large INT8 | Micro-F1 des champs | 76,72 % |
| Donut | Exactitude numérique | **88,79 %** |
| PaddleOCR-VL | Exactitude numérique | 70,55 % |

Le **micro-F1** combine précision et rappel en regroupant les décisions sur les champs. L’**exactitude numérique** mesure la justesse des valeurs numériques. Ces indicateurs répondent à des questions différentes.

La latence médiane de LayoutLMv3 Large passe de **2,00 s à 1,22 s par page** sur CPU dans Colab, soit 0,78 s économisée par page. L’écart de micro-F1 entre PaddleOCR avec règles et LayoutLMv3 Large INT8 est de **13,44 points** en faveur de PaddleOCR avec règles.

L’[évaluation locale du mode Haute précision](reports/local-test/README.md) sur 230 pages de test reconstituées donne **88,00 % de micro-F1**, avec 95,53 % sur 130 pages synthétiques et 32,97 % sur 100 reçus CORD. L’exactitude numérique globale atteint 64,49 %. Les 230 identifiants de page et les valeurs de référence concordent avec le manifeste Colab. Les 130 fichiers synthétiques locaux ont des empreintes différentes de celles de Colab. [Suivi des expériences](PROGRESS.md) · [Rapport 09](https://drive.google.com/file/d/1QEHQfK3gYKp6xWuMYNpxXZm-CReqSyGZ/view) · [Rapport 10](https://drive.google.com/file/d/1Sj1JzcTJGcaC-7mfLeONG46DfYA3mAY_/view)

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
