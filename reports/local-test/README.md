# Évaluation locale du mode Haute précision

Le [script](../../research/local_test.py) a traité 230 images individuelles sur CPU, sans correction humaine, appel à Groq ou réentraînement. Les 230 prédictions portent la trace de Tesseract et de LayoutLMv3 Large INT8. Les scores mesurent l’ensemble de la chaîne, règles comprises. Ils ne permettent pas d’isoler l’apport du modèle.

| Population | Pages | Documents | Précision | Rappel | Micro-F1 | Montants exacts | Temps médian par page |
|---|---:|---:|---:|---:|---:|---:|---:|
| Factures synthétiques FR/EN | 130 | 82 | 96,24 % | 94,83 % | 95,53 % | 241/246 (97,97 %) | 4,13 s |
| Reçus indonésiens CORD | 100 | 100 | 57,50 % | 23,12 % | 32,97 % | 46/199 (23,12 %) | 4,10 s |
| Ensemble | 230 | 182 | 93,40 % | 83,18 % | 88,00 % | 287/445 (64,49 %) | 4,12 s |

Le [calcul des scores](../../research/evaluate.py) cumule les vrais positifs, faux positifs et faux négatifs sur les champs supervisés. Les factures synthétiques couvrent neuf champs et pèsent davantage dans le micro-F1. CORD évalue uniquement les montants exploitables du sous-total, de la taxe et du total. Le temps au 95e percentile atteint 8,44 s sur l’ensemble.

**Limite principale.** Sur CORD, 128 des 199 montants attendus manquent dans les prédictions et 25 sont incorrects. Pour le seul total, 23 valeurs sur 95 sont justes, contre 78 sur 82 sur les factures synthétiques. Le résultat global ne démontre donc pas une fiabilité équivalente sur des factures marocaines réelles. Ces résultats ne sont pas directement comparables aux scores de validation du notebook 09.

**Provenance.** Test reconstitué à partir de la partition locale synthétique (500 documents générés, graine 41, arabe désactivé) et du [test officiel CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98/data). Les empreintes du fichier CORD et des poids ONNX ont été vérifiées. Les 230 identifiants de page et les valeurs de référence concordent avec le manifeste Colab. Les 130 fichiers synthétiques locaux ont des empreintes différentes de celles de Colab. Il s’agit d’une évaluation locale de la configuration déployée. Aucun classement final des autres modèles n’a été effectué.

[Protocole et identifiants](protocol.json) · [Métriques par champ](metrics.json)

Pour reprendre une exécution interrompue sur ce poste, utiliser `.\.venv\Scripts\python.exe -m research.local_test` depuis la racine. Les prédictions et les listes d’erreurs sont dans `.runtime/local-test/`. Conserver ce test à l’écart des ajustements de seuils et des futures données d’entraînement.
