# Données réelles et schéma financier

Les tickets de caisse servent à tester la lecture de montants et de champs courts. L'évaluation de factures marocaines demande aussi un lot réel autorisé qui représente les fournisseurs, les langues, les tableaux et les erreurs de numérisation attendus. Conserver l'origine de chaque page pour pouvoir publier les résultats par corpus.

## Sources et droits

| Corpus | Annotations utilisables | Conditions et provenance |
| --- | --- | --- |
| CORD v2 | Tickets indonésiens, mots, quadrilatères, classes sémantiques et structure de caisse. La diffusion publique compte 800 exemples d'apprentissage, 100 de validation et 100 de test avant dédoublonnage. | CC BY 4.0. Conserver l'attribution à Park et al. et NAVER CLOVA, l'URL de la licence et la description des transformations lors de la redistribution. [Projet original](https://github.com/clovaai/cord) · [Révision utilisée](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98) · [Licence](https://creativecommons.org/licenses/by/4.0/) |
| SROIE | Localisation et transcription de lignes. La tâche d'extraction fournit société, date, adresse et total. Le schéma FinDoc représente société, date et total. | L'étendue des droits sur les images et les annotations doit être vérifiée pour la copie utilisée. L'import s'effectue depuis un répertoire local obtenu sous les conditions applicables. [Publication des organisateurs](https://arxiv.org/abs/2103.10213) · [Portail RRC](https://rrc.cvc.uab.es/?ch=13) |
| FUNSD | Mots, boîtes, groupes et relations sur 199 formulaires. La conversion sert à l'OCR. Les rôles de question et réponse décrivent la structure d'un formulaire. | Conditions EPFL pour la recherche et l'enseignement non commerciaux. Les droits sur les images doivent aussi être vérifiés. Conserver ce corpus dans l'expérience académique autorisée. [Projet](https://guillaumejaume.github.io/FUNSD/) · [Annotations](https://guillaumejaume.github.io/FUNSD/description/) · [Conditions](https://guillaumejaume.github.io/FUNSD/work/) |

La révision CORD est figée dans le code. Chaque import génère un fichier `provenance.json` avec l'attribution, les conditions, les transformations, les nombres de pages et l'empreinte du manifeste. Pour une source locale, archiver les conditions obtenues et l'identifiant de la distribution avec l'expérience. Une autorisation d'usage académique doit être réexaminée avant toute promotion d'un modèle vers une autre utilisation.

## Contrat d'une page

Chaque ligne UTF-8 de `pages.jsonl` correspond à une page. Le chemin `image` est relatif au répertoire du manifeste. La numérotation de `page` commence à 1. Les vecteurs `words`, `boxes` et `labels` sont parallèles. Une boîte contient les entiers `[gauche, haut, droite, bas]` dans l'intervalle 0–1000. Les étiquettes prennent les formes `O`, `B-total` et `I-total`, avec une clé financière en minuscules.

| Clé financière | Sens | Couverture des sources publiques |
| --- | --- | --- |
| `supplier` | Nom de l'émetteur | SROIE `company` |
| `customer` | Nom du client | Aucune des trois sources |
| `invoice_number` | Référence de la facture | Aucune des trois sources |
| `date` | Date d'émission ou du ticket | SROIE `date` |
| `currency` | Devise exprimée sur la pièce | Aucune des trois sources |
| `subtotal` | Sous-total imprimé | CORD `sub_total.subtotal_price` |
| `vat` | Montant distinct de taxe sur la pièce | CORD `sub_total.tax_price`. La nature juridique de cette taxe dépend du document. |
| `total` | Montant total de la pièce | SROIE `total`, CORD `total.total_price` |
| `payment_terms` | Conditions de paiement | Aucune des trois sources |

**Supervision partielle.** `fields` stocke des chaînes et `field_text` garde la valeur annotée telle qu'affichée. `supervised_fields` indique les classes couvertes par la source pour cette page. Les champs extérieurs à ce masque doivent être exclus du calcul des faux positifs et des absences. `span_fields` contient les valeurs localisées sans ambiguïté. Pour entraîner un classifieur de jetons avec un alignement incomplet, écarter la page si `set(fields) - set(span_fields)` est non vide. Les autres pages peuvent encore servir à Donut ou à une évaluation de valeurs au niveau document. L'indicateur `tasks` sélectionne la tâche pertinente. FUNSD produit uniquement `ocr`.

**Montants et texte.** Sur CORD, les montants tels que `14,000` et `14.000` correspondent à des groupements de milliers. L'adaptateur conserve la représentation originale et produit `14000` pour l'évaluation numérique. Une forme ambiguë est signalée dans `quality_notes` et exclue du masque. Les montants « taxe et service », montants payés, monnaie rendue, prix unitaires et taux ne sont pas mappés à la TVA ou au total. Le code ne déduit pas la devise de la langue du ticket. `reference_text` reproduit l'ordre des régions annotées. CORD omet certaines régions lors de la diffusion publique. Pour la CER et la WER, comparer les régions correspondantes ou utiliser une transcription intégrale relue. Sur SROIE, tous les mots d'une ligne partagent sa boîte annotée et `box_granularity` vaut `line`.

## Import reproductible

Ces commandes s'exécutent depuis la racine du projet avec Pillow installé. L'option CORD demande également le paquet `datasets` avec prise en charge des images et environ 2,31 Go de lecture réseau pour l'ensemble de la diffusion. Utiliser un répertoire de destination nouveau à chaque version. L'import publie le répertoire final après validation.

```bash
python -m research.public_data cord --download --out data/cord-v2
python -m research.public_data sroie --input data/private/sroie --out data/sroie-v1
python -m research.public_data funsd --input data/private/funsd --out data/funsd-academique-v1
```

- SROIE accepte les sous-dossiers `train`, `validation` et `test`, contenant `img/ID.jpg`, `box/ID.txt` et, selon la disponibilité, `entities/ID.txt` ou `entities/ID.json`. Les huit coordonnées de chaque quadrilatère précèdent sa transcription, qui peut contenir une virgule. L'absence d'un fichier d'entités limite la page à l'OCR.
- FUNSD accepte les répertoires officiels `training_data` et `testing_data` contenant `images/ID.png` et `annotations/ID.json`. Spécifier le répertoire parent de ces deux dossiers.
- L'interface Python est `import_public(source, output, *, input_dir=None, download=False, groups_csv=None)`. Elle renvoie le chemin du jeu publié. Les fonctions `cord_page`, `sroie_page` et `funsd_page` permettent de convertir une annotation isolée sans téléchargement.

## Fuites et lots de test

L'import compare les pixels décodés, une empreinte visuelle sur 64 bits et le rapport d'aspect. Les copies identiques et les correspondances proches relient les documents à une famille, tout comme un fournisseur ou un modèle connu. Un écart d'au plus trois bits et un rapport d'aspect proche servent au regroupement conservateur. Un chevauchement entre partitions écarte les pages de la partition de priorité inférieure, avec priorité au test officiel, puis à la validation. Les identifiants écartés sont conservés dans la provenance. En l'absence de validation officielle et avec au moins deux familles d'entraînement, environ 15 % des familles d'entraînement constituent la validation, de manière déterministe.

Les métadonnées publiques de CORD et FUNSD laissent de nombreux fournisseurs et modèles inconnus. Un hachage perceptuel peut manquer un exemplaire recadré ou un modèle commun. Pour évaluer les modèles non vus, relire les documents et fournir un CSV complet de colonnes `doc_id,supplier,template`, avec un identifiant stable par fournisseur et par famille de mise en page. Produire ensuite un nouvel import avec `--groups groupes.csv`. Sans cette revue, les résultats portent sur la partition publique après audit automatique. Lorsque plusieurs corpus sont réunis, refaire les contrôles de groupes et de quasi-doublons sur leur union avant l'apprentissage. Garder tous les scans, variantes et pages d'un même original dans le même lot.

Enregistrer séparément les cohortes réelle, synthétique et mixte. Régler les paramètres et les seuils sur la validation. Réserver le lot réel final aux essais du modèle gelé, et conserver les nombres de documents, de pages et de champs évaluables pour chaque source, langue et dégradation.

## Assemblage et revue visuelle

La commande suivante assemble les sources locales et génère une nouvelle version autonome. Chaque répertoire source contient son manifeste et ses images.

```shell
python -m research.assemble data/ma data/cord --out data/mixed-v1
```

Le traitement travaille sur les groupes documentaires, les empreintes de pixels et les liens connus de fournisseur, modèle et original. Les recouvrements de groupes privilégient le test puis la validation. Une recherche bornée par distance de Hamming repère des images visuellement proches entre partitions. Les candidats ambigus sont mis en quarantaine. Examiner les deux images de chaque paire dans `near-review.csv` et renseigner `distinct` ou `same_original` si l’examen est concluant. Réassembler dans un nouveau répertoire avec `--decisions revue.csv`. Une distance perceptuelle faible ne suffit pas à prouver une duplication.

Le dossier produit contient `pages.jsonl`, `pages.real-test.jsonl`, les index d’entraînement `train.real.jsonl`, `train.synthetic.jsonl`, `train.mixed.jsonl`, les images, les décisions et les empreintes de version. Les origines dont les familles de mise en page sont inconnues doivent être signalées dans l’analyse de généralisation.
