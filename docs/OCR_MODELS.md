# Reconnaissance des documents financiers

## Contrat des moteurs

Le comparatif utilise les mêmes images, les mêmes transcriptions de référence et la même fonction d’extraction financière pour chaque moteur. La langue de référence est fournie au moteur pour isoler la performance de lecture. Une évaluation du routage automatique doit aussi compter les erreurs de détection de langue.

| Moteur | Entrée et résultat | Interprétation |
| --- | --- | --- |
| `tesseract` | Image originale, reconnaissance TSV, mots, rectangles et confiance | Référence directe OCR + regex. Le traitement OpenCV conditionnel de l’application peut être mesuré séparément. |
| `paddle` | PP-OCRv5, détection d’orientation, zones, mots et confiance de ligne | Le score de reconnaissance de chaque ligne est transmis à ses mots. Les rectangles de ligne utilisés faute de segmentation sont identifiés par `geometry_levels`. |
| `structure` | PP-StructureV3, blocs ordonnés, texte, balisage des tableaux et cellules disponibles | Examiner en particulier les montants inscrits dans des colonnes et les en-têtes sur plusieurs lignes. |
| `vlm` | PaddleOCR-VL 0.9B, analyse de page, blocs et tableaux | Les montants dérivés des blocs générés restent des prédictions expérimentales. Le JSONL enregistre les contrôles comptables et les pièces sources nécessaires à la revue. |

Les adaptateurs acceptent une image PIL. Les rectangles sont exprimés dans le repère de **l’image fournie** entre 0 et 1000. Une rotation détectée par Paddle est annulée dans les coordonnées, ce qui permet la superposition sur l’original. Le redressement non linéaire est désactivé afin de préserver cette correspondance. Le texte suit l’ordre de lecture du moteur. Le balisage des tableaux constitue une donnée brute à afficher comme texte. [Contrat de résultats OCR](https://www.paddleocr.ai/v3.3.0/en/version3.x/pipeline_usage/OCR.html) · [PP-StructureV3](https://www.paddleocr.ai/v3.3.0/en/version3.x/pipeline_usage/PP-StructureV3.html) · [Rotation du repère PaddleX](https://raw.githubusercontent.com/PaddlePaddle/PaddleX/release/3.3/paddlex/inference/pipelines/components/common/warp_image.py)

## Installation de l’expérience

Le comparatif cible `paddleocr==3.3.2`, `paddlex==3.3.10` et `paddlepaddle-gpu==3.2.1`. Utiliser l’environnement Colab du guide, Python 3.10 à 3.12 et un GPU compatible avec la roue CUDA 12.6. Les modèles de langue Tesseract nécessaires sont `eng`, `fra` et `ara`, auxquels s’ajoute `ind` pour CORD. Installer `msa` si le manifeste contient des pages malaises. Les modèles Paddle sont téléchargés au premier appel et une seule configuration de moteur est conservée en cache. [Dépendances de PaddleOCR 3.3.2](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.3.2/pyproject.toml) · [Installation GPU et safetensors](https://www.paddleocr.ai/v3.3.2/en/version3.x/pipeline_usage/PaddleOCR-VL.html)

```bash
python -m research.ocr_experiment /chemin/dataset/pages.jsonl /chemin/mesures --engines tesseract --split validation
python -m research.ocr_experiment /chemin/dataset/pages.jsonl /chemin/mesures --engines paddle --device gpu:0 --split validation
python -m research.ocr_experiment /chemin/dataset/pages.jsonl /chemin/mesures --engines structure --device gpu:0 --split validation
python -m research.ocr_experiment /chemin/dataset/pages.jsonl /chemin/mesures --engines vlm --device gpu:0 --split validation
```

Le chemin de chaque image est relatif au dossier du manifeste, ou au dossier fourni par `--dataset-root`. `--limit` permet un premier essai. Chaque moteur produit `<moteur>/validation.jsonl` et `<moteur>/validation.metrics.json`. Un traitement interrompu conserve ses lignes écrites dans un fichier `.partial.jsonl`. Relancer seulement le moteur concerné. Réserver `--split test` à l’évaluation finale après le choix des paramètres.

Le CER et le WER cumulent les distances d’édition sur toutes les pages, avec normalisation Unicode NFC, espaces normalisés et casse préservée. L’exactitude des champs porte sur les champs de référence renseignés. Les montants passent par la normalisation décimale commune. Les résultats détaillent langue et source. Une métrique sans dénominateur est enregistrée comme `null`. Pour comparer les chiffres hors échantillon, contrôler le SHA-256 du manifeste, la liste des identifiants de page et la version des images dans la fiche du jeu de données. Le SHA-256 des prédictions accompagne chaque rapport.

La latence couvre l’OCR et l’extraction des champs sur une image déjà décodée. La première page inclut l’initialisation du moteur et éventuellement le téléchargement de ses poids. Précharger le cache dans une exécution de découverte, puis relancer chaque moteur dans un nouveau processus pour mesurer le démarrage avec les poids sur disque. Le pic RSS échantillonné inclut les processus enfants de Tesseract. NVML mesure la VRAM attribuée aux processus lorsque le pilote l’expose. Les pics sont échantillonnés toutes les 40 ms. Les percentiles incluent les changements de modèle de langue.

## Expérience de vision-langage et licence

PaddleOCR-VL combine un encodeur visuel à résolution dynamique et un décodeur ERNIE. Les auteurs indiquent une prise en charge de 109 langues. FinDoc mesure séparément les performances sur ses factures en français, anglais et arabe, puis les rapproche des résultats sur reçus réels. Le modèle diffuse ses poids sous Apache 2.0. Les cartes officielles du détecteur PP-OCRv5 et du reconnaisseur latin indiquent également Apache 2.0. Conserver les avis applicables de chaque module et la liste des fichiers distribués lors de l’export. [Fiche officielle du VLM](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) · [Détecteur](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det) · [Reconnaisseur latin](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec)

Le moteur natif prend en charge le CPU x64 et des GPU CUDA. Pour le VLM, l’éditeur prescrit une version spécifique de safetensors, d’où l’installation dans un environnement dédié. Une estimation des poids BF16 pour 0,9 milliard de paramètres donne environ 1,7 Gio. Le budget réel comprend également l’analyse de mise en page, les activations, le cache de génération et les bibliothèques. Mesurer la VRAM maximale et les pages par minute sur le GPU attribué. Le nombre de paramètres ne suffit pas pour dimensionner un déploiement. [Prise en charge matérielle et installation](https://www.paddleocr.ai/v3.3.2/en/version3.x/pipeline_usage/PaddleOCR-VL.html)

Une adaptation ciblée devient pertinente si les erreurs de validation se concentrent sur un motif reproductible, par exemple l’ordre des colonnes ou les séparateurs décimaux. Constituer alors des paires région–transcription vérifiées, geler le jeu réel et comparer le modèle d’origine à l’adaptation sur les mêmes régions. La documentation décrit le SFT du module de reconnaissance via ERNIEKit. La faisabilité de LoRA ou QLoRA dépend du support des couches et du backend de quantification dans la version retenue. Le premier passage du notebook évalue les poids publiés. La promotion suppose une mesure de la précision numérique et du coût sur les documents ciblés. [Ajustement supervisé du VLM](https://www.paddleocr.ai/v3.3.2/en/version3.x/pipeline_usage/PaddleOCR-VL.html#5-model-fine-tuning)
