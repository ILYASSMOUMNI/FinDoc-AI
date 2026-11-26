# FinDoc AI · Suivi de réalisation

## État au 25 novembre 2026

Le dépôt initial contenait un titre dans README.md. Le système local et les expériences Colab ont été créés depuis cette base. Le cahier des charges antérieur évoqué dans la demande demeure indisponible pour vérifier la couverture historique du frontend, de la sécurité et des livrables académiques.

| Domaine | État vérifié | Opération restante |
| --- | --- | --- |
| Application locale | Upload, file SQLite, PDF natif, OCR d’images et de PDF scannés, déduplication, revue versionnée, citations et calculs vérifiés. Trois PDF scannés ont emprunté l’API HTTP jusqu’à la revue. | Essai avec des pièces autorisées représentatives. Les performances de concurrence élevée et du service GPU restent à mesurer. |
| Baseline | Classificateur naïf Bayes, coordonnées et confiances Tesseract, détection d’orientation, prétraitement OpenCV et extraction par règles. Comparaison appariée ci-dessous. | Évaluer le classificateur de type sur un corpus annoté et le baseline sur les documents réels. |
| Données | 500 factures marocaines produites localement, 813 pages avant audit. Après contrôle inter-partitions, 541 pages en train, 125 en validation et 130 en test. L’audit a écarté provisoirement 17 pages associées à 8 paires visuellement proches. | Examiner les paires, exécuter le corpus mixte avec CORD dans 01, importer les copies autorisées SROIE/FUNSD selon leurs conditions. L’arabe exige libraqm et une évaluation distincte. |
| OCR et VLM | Adaptateurs versionnés pour PaddleOCR, PP-StructureV3 et PaddleOCR-VL. Le benchmark conserve mots, géométrie, provenance, tables et mesures par langue. | Exécuter 02 et 08 sur Colab pour vérifier les poids réels, les sorties et la mémoire allouée. |
| Modèles de documents | LayoutLMv3 et Donut ont effectué apprentissage, validation et export sur CPU avec des modèles de test miniatures. Une incompatibilité de la boucle Trainer de Donut a été corrigée pendant ce test. | Ajuster les vrais poids Base, Large et Donut sur A100. Comparer données réelles, synthétiques et mixtes. |
| HPO et choix du modèle | Recherche Optuna sur validation, budget, élagage, arrêt précoce, reprise et comparaison de cohortes. | Exécuter le budget retenu et fixer les seuils après analyse du baseline réel. Aucune architecture de production n’a été sélectionnée. |
| Anomalies | Règles, Isolation Forest, One-Class SVM et autoencodeur comparés sur la génération locale. 82 documents de validation avant l’audit visuel, dont 15 anomalies arithmétiques. | Mesurer sur une cohorte réelle étiquetée avant toute interprétation métier. |
| Recherche | BM25, encodeurs multilingues optionnels, RRF, reranking, filtres, sources par page et agrégats SQL vérifiés. | Comparer E5, BGE-M3 et reranking sur les mêmes annotations avec l’expérience optionnelle de 09. |
| Optimisation | Export ONNX et INT8 exécuté sur un modèle miniature, avec exécution séparée de PyTorch, ORT et ORT INT8. | Refaire les mesures des vrais modèles sur le PC Windows. Distillation et adaptation LoRA restent conditionnées aux résultats. |
| Exploitation | Exports à sommes de contrôle, cartes, checkpoints séparés, télémétrie, suivi MLflow, promotion explicite et retour arrière. | Valider et enregistrer les futurs artefacts Colab. Aucun modèle de test ou génératif activé par défaut. |

## Mesures du baseline sur Windows

Cohorte exploratoire de **12 pages anglaises synthétiques**, représentant 7 factures et 93 champs attendus, dont 21 montants. Les 12 pages appartiennent à la validation et ont toutes été conservées par l’audit de similarité. Le test final n’a servi ni au réglage ni aux mesures ci-dessous. Les durées proviennent d’un passage par configuration sur un PC partagé.

| Mesure | Tesseract brut + règles | Pipeline académique avec orientation et OpenCV |
| --- | ---: | ---: |
| Champs exacts | 72/93 (77,42 %) | 85/93 (91,40 %) |
| Montants exacts | 18/21 | 21/21 |
| CER | 18,56 % | 3,46 % |
| WER | 38,28 % | 10,50 % |
| Micro-F1 des champs | 0,8623 | 0,9392 |
| Latence médiane par page | 1,71 s | 3,91 s |
| P95 par page | 4,10 s | 8,91 s |
| Pic RSS échantillonné, processus OCR inclus | 94,18 Mio | 115,76 Mio |

Le nom du client reste une source d’erreur après correction d’orientation, avec 7 correspondances sur 12. La concordance numérique parfaite couvre 21 montants de cette seule cohorte. Les reçus publics et les pièces marocaines réelles nécessitent leurs propres mesures. [Tableau](reports/local-baseline/comparison.csv) · [Courbe de Pareto](reports/local-baseline/pareto.png) · [Erreurs de la chaîne académique](reports/local-baseline/academic-errors.json)

Le profil de trois PDF image traités en mode équilibré par un worker a donné **2,53 documents/minute**, une médiane de **26,96 s** et un P95 de **31,77 s** par document. La lecture OCR dominait le temps de traitement. La liste paginée servie par HTTP a pris 43,09 ms en médiane sur 25 requêtes. La requête SQLite seule a pris 0,042 ms en médiane sur 30 lectures. [Profil de l’application](reports/local-baseline/application.json)

Sur les anomalies synthétiques injectées par modification du TTC, la règle arithmétique a atteint un F1 de 1,00. Isolation Forest a obtenu 0,316, le SVM et l’autoencodeur 0,309 chacun. Les seuils ont été ajustés sur cette validation. Ces valeurs décrivent la détection de l’incohérence générée. [Mesures des quatre méthodes](reports/local-baseline/anomaly-validation.json)

## Opération Colab en attente

**Exécution GPU · utilisateur.** Importer `notebooks/colab/findoc-source.zip` dans `Mon Drive/FinDocAI/`, ouvrir le carnet 00, choisir A100 et exécuter toutes les cellules. Renvoyer le .ipynb exécuté et `00/result.json`. Poursuivre avec 01 et 02 selon le guide. Les carnets 03 à 10 ont été livrés pour les expériences dépendantes, avec leurs entrées, sorties, configurations et conditions de reprise. [Protocole détaillé](COLAB_GUIDE.md)

**Intégration · Codex.** Inspecter les éventuelles erreurs des carnets retournés, contrôler les checksums et les versions, recharger le modèle et son processeur, reproduire des prédictions et comparer la cohorte réelle. La validation finale, la promotion et la qualification de production restent ouvertes jusqu’à ces contrôles.

## Reprise du carnet 02

Le retour Colab indique un arrêt du sous-processus de benchmark avec le code 1. La trace interne manque pour attribuer la cause sur GPU. La version corrigée affiche le moteur courant et conserve la sortie complète dans `02/execution.log`. Un défaut TSV de Tesseract reproduit localement a aussi été corrigé. Reprendre uniquement 02 avec le même corpus et le même identifiant de série. Les résultats complets dont les empreintes correspondent sont réutilisés. Si l’erreur persiste, retourner le journal et le carnet exécuté.
Retour 02 suivant : le journal Drive confirme un AttributeError dans PP-StructureV3 au moment de compléter les boîtes de mise en page. Le carnet corrige ce cas pour PaddleX 3.3.10 dans son environnement isolé. Régression locale vérifiée sur boîtes NumPy et listes. Reprise GPU du moteur structure en attente.
Carnet 03 : 410 étapes terminées selon le journal Colab. Doublon regime corrigé dans les paramètres MLflow de 03 à 05. Reprendre avec la même configuration pour vérifier et réutiliser le modèle exporté. Confirmation sur Drive de mlflow.json et de 03/result.json en attente.
Carnet 04 : le modèle LayoutLMv3 Large de Transformers 4.49 refuse le gradient checkpointing. Le code vérifie désormais la prise en charge avant de l’activer et conserve le test VRAM. La reprise sur A100 reste à vérifier.

## Audit des onze carnets

Les onze fichiers passent la validation du format Jupyter et de l’archive source. Les essais locaux ont exécuté la génération et l’assemblage synthétiques, Tesseract, les entraînements miniatures Base, Large et Donut avec MLflow, une reprise de 04, un essai Optuna, la détection d’anomalies, la comparaison validation et test, ainsi que l’export ONNX et la mesure INT8. Le carnet 00 a été vérifié pour le cas sans CUDA. Le rapport 08 a été testé avec une sortie VLM simulée. Les poids complets, PaddleOCR, PP-StructureV3 et PaddleOCR-VL sur A100, ainsi que les téléchargements des corpus publics depuis Colab, restent à vérifier avec le runtime de l’utilisateur.

Les carnets de cette livraison chargent le ZIP par version d’interface. Les corrections compatibles se déploient désormais en remplaçant uniquement ce ZIP dans Drive. Les résultats existants sont réutilisés après vérification. La reprise OCR conserve les pages partielles complètes compatibles. [Instructions de reprise](COLAB_GUIDE.md)

Le retour Colab du carnet 08 montre que les poids ont été téléchargés avant l’échec du tokenizer. Le code généré de SentencePiece demandait Protobuf 7.36.1, tandis que le runtime chargeait 6.33.4. Le ZIP épingle SentencePiece 0.2.0 et Protobuf 6.33.6 pour 08 et vérifie le chargement de son schéma avant l’inférence. Compatibilité vérifiée localement. Reprise GPU à confirmer.

Le journal suivant confirme que la correction Protobuf et le chargement des poids ont réussi. L’inférence révèle le problème de conversion scalaire suivi dans PaddleOCR #17597. Le carnet 08 fixe NumPy à 1.26.4 lors de la résolution conjointe des dépendances Paddle et vérifie la version chargée. Le benchmark GPU reste à relancer.

## Résultats Colab constatés le 26 novembre 2026

Le benchmark PaddleOCR-VL du carnet 08 a produit son rapport sur les 230 pages de validation. Le carnet 09 a publié la comparaison de validation et le carnet 10 a exporté et mesuré LayoutLMv3 Large avec ONNX et INT8. Sur validation, PaddleOCR présente le meilleur micro-F1 global des champs parmi les modèles évalués dans le carnet 09 (0,9016) et Donut la meilleure exactitude numérique (88,79 %). Le carnet 08 relève 70,55 % d’exactitude numérique pour PaddleOCR-VL, avec une latence médiane de 7,57 s par page.

Pour LayoutLMv3 Large, INT8 atteint 0,7672 de micro-F1 contre 0,7677 pour PyTorch, avec une latence médiane de 1,22 s contre 2,00 s dans les mesures CPU de Colab. Les poids d’origine restent la référence. [Comparaison 09](https://drive.google.com/file/d/1QEHQfK3gYKp6xWuMYNpxXZm-CReqSyGZ/view) · [Comparaison 10](https://drive.google.com/file/d/1Sj1JzcTJGcaC-7mfLeONG46DfYA3mAY_/view)

L’évaluation finale reste à exécuter sur les 230 pages réservées au test, dont 100 reçus CORD réels et 130 pages synthétiques. Garder les paramètres et les poids actuels pour cette mesure. Les résultats CORD et les résultats synthétiques doivent rester lisibles séparément dans l’interprétation. Les mesures CPU sur le poste cible et la revue de licence restent nécessaires avant la promotion.

Le véritable export Colab LayoutLMv3 Large INT8 est installé sur le poste Windows en mode **Haute précision**, avec son graphe et son processeur vérifiés contre le manifeste du carnet 10. Un essai local isolé a confirmé l’exécution du modèle dans la file applicative, la présence de sa trace par page et l’ajout du montant de 120,00 MAD au total SQL après revue humaine. L’évaluation sur la partition finale reste ouverte.
