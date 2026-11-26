# FinDoc AI

Atelier local de lecture et de vérification de pièces financières. Importer un PDF ou une image, ouvrir le document dans la file, puis vérifier les champs et leurs pages sources. L’assistant retrouve les passages cités. La question « total des factures en MAD » calcule la somme exacte des montants vérifiés.

Le texte extrait reste consultable même si des champs sont absents. Pour vérifier une facture et l’inclure dans les totaux, renseigner le total TTC et la devise. Le fournisseur, le numéro, la date, le montant HT et la TVA peuvent rester vides.

## Compléter une facture

FinDoc AI calcule le montant HT, la TVA ou le total TTC manquant lorsque les deux autres montants sont disponibles. Les résultats calculés sont indiqués dans la fiche et restent à vérifier. Pour un document déjà importé, ouvrir la fiche et cliquer sur **Calculer le montant manquant**.

Pour activer **Compléter avec Groq**, créer ou ouvrir `.env` à la racine du projet, à côté de `README.md`, puis enregistrer la clé après `=`. Git ignore ce fichier.

```dotenv
GROQ_API_KEY=
```

FinDoc AI relit `.env` à chaque demande à Groq. Si la ligne est vide ou le fichier absent, il utilise `GROQ_API_KEY` de l’environnement du serveur.

Le bouton **Compléter avec Groq** envoie des extraits du texte OCR de cette facture. Les suggestions citent la page d’origine et remplissent les champs vides dans la fiche avant vérification. Le calcul des montants reste disponible sans clé.

## Démarrage sur Windows

Depuis ce checkout, lancer la commande suivante puis ouvrir le tableau de bord sur le port affiché.

```powershell
.\.venv\Scripts\python.exe -m findoc.server
```

[Tableau de bord local](http://127.0.0.1:8765/)

Le tableau de bord peut être utilisé dès maintenant avec l’OCR installé. Pour essayer le modèle INT8 de Colab en mode Haute précision, suivre l’installation locale. Le test final sur la partition réservée sert à qualifier les performances. [Installation du modèle INT8](docs/DEPLOYMENT.md)

## Essayer une facture

Sur le tableau de bord, cliquer sur **Essayer une facture exemple**. Le document fictif `MA-41-000068` contient un total de **32 779,24 MAD**. Vérifier les champs dans la fiche, puis demander à l’assistant « Total de la facture MA-41-000068 ». Les montants proviennent des factures vérifiées et la réponse cite la page source.

La [facture basse résolution](findoc/static/facture-demo-basse-resolution.jpg) permet de comparer les modes Équilibré et Haute précision. Sur le poste de test, le modèle INT8 a retrouvé le client **Coop Rabat**, que l’OCR avec règles avait omis. Le total extrait restait à corriger manuellement en **43 403,74 MAD**.

## Essayer les états financiers

Dans le tableau de bord, cliquer sur **Essayer un état financier**, ou importer le [PDF de démonstration](findoc/static/etats-financiers-demo.pdf). Chaque tableau présente les postes, périodes, devises et unités de présentation. Vérifier les cellules en consultant **Ouvrir l’original** ou le texte de la page. Après **Enregistrer la vérification**, utiliser **Télécharger le CSV**. Le CSV conserve une ligne par poste et période, avec le numéro de page et le multiplicateur des montants.

Le PDF fictif contient un **bilan**, un **compte de résultat** et un **tableau des flux de trésorerie**, avec des colonnes 2025 et 2024 en milliers de MAD. Le bilan 2025 affiche 600,00 pour le total de l’actif et du passif, soit 600 000 MAD. Le [bilan scanné](findoc/static/bilan-demo-scan.jpg) utilise l’OCR. Si le scan masque les titres des colonnes, saisir 2025 et 2024 dans les en-têtes à partir de l’original. Les postes d’états financiers restent dans leur tableau lors de la vérification et de l’export.

L’extraction utilise la géométrie des lignes et des colonnes dans les PDF et scans de tableaux financiers. Les dispositions irrégulières et les en-têtes peu lisibles demandent une revue. LayoutLMv3 INT8 reste disponible pour les factures dans le mode Haute précision.

## Démonstration de l’assistant

1. Ouvrir le PDF fictif avec **Essayer un état financier**, puis cliquer sur **Analyser dans l’assistant**. La synthèse indique si les valeurs proviennent d’une extraction à vérifier ou d’un tableau déjà vérifié. Chaque réponse cite les pages utilisées.
2. Demander « Compare le chiffre d’affaires 2025 et 2024 ». Le résultat attendu est une hausse de **100 000 MAD (12,82 %)**, calculée avec le multiplicateur des montants en milliers.
3. Demander « Calcule la marge nette 2025 et 2024 ». Le résultat attendu est **5,14 %** pour 2025 et **4,62 %** pour 2024. La réponse présente le calcul avec le résultat net et le chiffre d’affaires.
4. Demander « Le bilan 2025 est-il équilibré ? ». Le total de l’actif et celui du passif valent chacun **600 000 MAD** dans le fichier exemple.

Pour présenter le modèle entraîné, importer la [facture basse résolution](findoc/static/facture-demo-basse-resolution.jpg) une fois en mode Équilibré et une fois en Haute précision. Le champ **Client** récupéré par INT8 cite le modèle. Le total reste un cas de contrôle manuel. Les chiffres de notebooks 09 et 10 décrivent la validation Colab. Éviter de les présenter comme les résultats du test final.

Pour une nouvelle installation, installer Python 3.11 et Tesseract avec les langues souhaitées, puis exécuter ces commandes.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe tools/install_languages.py
.\.venv\Scripts\python.exe -m findoc.server
```

## Entraînement et résultats

- [Guide Colab](COLAB_GUIDE.md) · Runtime, fichiers, ordre d’exécution, reprise et restitution.
- [Carnets et archive source](notebooks/colab/) · Onze notebooks exécutables avec explications en français.
- [Suivi du projet](PROGRESS.md) · Mesures locales, limites de validation et opérations en attente.
- [Résultats du baseline](reports/local-baseline/comparison.csv) · Comparaison appariée sur douze pages synthétiques de validation.
- [Données et annotations](docs/DATASETS.md) · Schémas, licences, masques et contrôle des fuites.
- [Modèles OCR et VLM](docs/OCR_MODELS.md) · Versions Paddle, langues, géométrie et conditions de l’expérience.
- [Déploiement](docs/DEPLOYMENT.md) · API, routage CPU/GPU, recherche hybride, annotations, registre et retour arrière.

## Reproduction locale

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m research.data .runtime/synthetic-500 --count 500
.\.venv\Scripts\python.exe -m research.local_profile .runtime/synthetic-500 .runtime/profile 12
```

Les modèles, jeux de données et documents importés restent hors de Git. Le code applicatif est dans `findoc/`, les expériences dans `research/`. Reconstruire la paire ZIP/carnets après modification des modules avec `python tools/build_colab.py`.
