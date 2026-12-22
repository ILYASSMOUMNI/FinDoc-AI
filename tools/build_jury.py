"""Build portable, populated French notebooks from anonymised aggregate records."""

from pathlib import Path
import json
import html
import copy
import os
import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "soutenance"
D = json.loads((ROOT / "reports/soutenance/mesures.json").read_text("utf8"))
E = D["extraction"]
NAMES = {
    "base": (
        "03_layoutlmv3_base",
        "LayoutLMv3 Base",
        "Le modèle attribue des étiquettes aux mots fournis par Tesseract en utilisant le texte, leur position et l’image. Base sert de référence pour mesurer l’intérêt du modèle Large.",
    ),
    "large": (
        "04_layoutlmv3_large",
        "LayoutLMv3 Large",
        "Le modèle apprend à distinguer les rôles des mots avec le texte, les coordonnées et les pixels. On mesure ensuite les valeurs extraites avec le texte lu par Tesseract. Cette expérience précède la quantification INT8.",
    ),
    "donut": (
        "05_donut",
        "Donut",
        "Le décodeur génère les champs à partir de l’image, sans étape OCR séparée. Une sortie JSON valide peut contenir des montants erronés.",
    ),
    "tesseract": (
        "02a_tesseract",
        "Tesseract",
        "Lecture OCR directe suivie des règles de FinDoc AI. Ce témoin permet d’évaluer l’intérêt du prétraitement.",
    ),
    "academic": (
        "02b_tesseract_pretraite",
        "Tesseract avec prétraitement",
        "Correction de l’orientation et essai de contraste CLAHE si nécessaire, puis extraction par règles. Cette configuration porte le nom academic dans le rapport 09.",
    ),
    "paddle": (
        "02c_paddleocr",
        "PaddleOCR · PP-OCRv5",
        "PP-OCRv5 lit les mots. Les règles de FinDoc AI extraient les champs. Cette version Colab diffère de PP-OCRv4 installé en local.",
    ),
    "structure": (
        "02d_pp_structure",
        "PP-StructureV3",
        "Cette chaîne analyse la structure des pages. Ici, les règles exploitent sa transcription. Le score des champs ne mesure pas directement la qualité de la détection des tableaux.",
    ),
    "vlm": (
        "08_paddleocr_vl",
        "PaddleOCR-VL",
        "Le modèle vision-langage transcrit le document avant l’application des règles. Le micro-F1 est recalculé avec le même évaluateur que le carnet 09 à partir des prédictions du 08.",
    ),
    "local": (
        "10_application_int8",
        "FinDoc AI · Haute précision",
        "Test local du système complet sur CPU. Tesseract, LayoutLMv3 Large INT8 et les règles ont traité les 230 images une par une, sans intervention humaine. Les identifiants et les champs de référence correspondent à Colab. Les fichiers synthétiques locaux ont des empreintes différentes.",
    ),
}
AN = {
    "autoencoder": (
        "07a_autoencodeur",
        "Autoencodeur",
        "Le réseau reconstruit les caractéristiques des factures normales. Une erreur de reconstruction élevée déclenche une alerte.",
    ),
    "isolation_forest": (
        "07b_isolation_forest",
        "Isolation Forest",
        "Des arbres de partition aléatoires isolent les observations atypiques. Une observation facile à isoler reçoit un score de risque plus élevé.",
    ),
    "one_class_svm": (
        "07c_one_class_svm",
        "One-Class SVM",
        "L’algorithme apprend une frontière autour des observations normales. On applique un seuil au score d’écart à cette frontière.",
    ),
    "rules": (
        "07d_regles",
        "Contrôle arithmétique",
        "Les règles vérifient les incohérences chiffrées. Les anomalies injectées sont de même nature, ce qui favorise cette référence.",
    ),
}


def pct(x):
    return f"{x * 100:.2f} %".replace(".", ",")


def link(k):
    return "https://drive.google.com/file/d/" + D["ids"][k] + "/view"


def md(s):
    return nb.v4.new_markdown_cell(s.strip())


def code(s, hide=False):
    return nb.v4.new_code_cell(
        s.strip(), metadata={"jupyter": {"source_hidden": True}} if hide else {}
    )


def literal(x):
    return repr(x)


style = """
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
mer, bleu, ambre, encre, gris = '#08796e','#305bb0','#c65327','#142c46','#66768c'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'text.color':encre,
    'axes.labelcolor':encre,'axes.titleweight':'bold','axes.titlepad':14,
    'xtick.color':encre,'ytick.color':encre,'figure.dpi':115,'figure.facecolor':'white'})
def panneau(h=3.4,n=2):
    return plt.subplots(1,n,figsize=(11,h),layout='constrained')
def barres(ax,titre,noms,valeurs,couleur=mer,pourcent=False):
    y=np.arange(len(noms))
    ax.barh(y,valeurs,height=.59,color=couleur)
    ax.set_yticks(y,noms)
    ax.invert_yaxis()
    ax.set_title(titre,loc='left')
    ax.set_xlim(0,1.25 if pourcent else max(valeurs)*1.32)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for i,v in enumerate(valeurs):
        ax.text(v+.014*ax.get_xlim()[1],i,(f'{v:.1%}' if pourcent else str(v)).replace('.',','),va='center')
def matrice(ax,m,labels,titre):
    m=np.array(m)
    ax.imshow(m,cmap=LinearSegmentedColormap.from_list('mer',['#eff6fa',mer]),vmin=0)
    ax.set_xticks([0,1],labels)
    ax.set_yticks([0,1],labels)
    ax.set(xlabel='Prédiction',ylabel='Référence')
    ax.set_title(titre)
    for (i,j),v in np.ndenumerate(m):
        ax.text(j,i,str(v),ha='center',va='center',fontsize=17,weight='bold',
                color='white' if v>.55*m.max() else encre)
"""
eda = """
fig,(a,b)=panneau(3.1)
barres(a,'Corpus Colab · pages',['Entraînement','Validation','Test'],effectifs,[bleu,mer,gris])
barres(b,'Validation · langues',['Indonésien','Anglais','Français'],langues,[ambre,bleu,mer])
plt.show()
"""


def intro(title, desc, k):
    a = [
        md(
            f"# {title}\n\n**FinDoc AI  ·  Soutenance**\n\n{desc}\n\nLes graphiques sont déjà calculés. Les cellules fonctionnent aussi hors ligne avec Python, NumPy et Matplotlib. Les données utiles sont intégrées au carnet."
        ),
        code(style, True),
    ]
    if k not in AN and k != "local":
        a += [
            md(
                "## Exploration des données\n\nAprès contrôle, 1 778 pages sont réparties par groupes. La validation comporte 131 pages synthétiques en français ou en anglais et 99 reçus CORD en indonésien. Les langues et les sources varient ensemble, ce qui empêche d’isoler l’effet de la langue."
            ),
            code(
                "effectifs = "
                + literal(
                    [
                        sum(
                            v["pages"]
                            for key, v in D["counts"].items()
                            if key.startswith(p + "/")
                        )
                        for p in ("train", "validation", "test")
                    ]
                )
                + "\nlangues = "
                + literal([D["languages"][x] for x in ("id", "en", "fr")])
                + "\n"
                + eda
            ),
        ]
    return a


def learning(k):
    hist = D["history"][k]
    epoch, v = min(((e, v) for e, _, v in hist if v is not None), key=lambda x: x[1])
    info = {
        "base": "La perte de validation minimale se situe à la dernière mesure. On ne peut pas en déduire ce qu’aurait donné un entraînement plus long.",
        "large": "La perte de validation remonte légèrement après son minimum. Le dernier point d’entraînement et la dernière validation ne sont pas synchronisés.",
        "donut": "La perte de validation remonte après son minimum alors que la perte d’entraînement continue de baisser. Cette divergence suggère un début de surapprentissage.",
        "anom": "La perte mesure la reconstruction des factures normales. Une baisse ne garantit pas une bonne séparation des anomalies.",
    }[k]
    points = "\n".join("    " + repr(row) + "," for row in hist)
    return [
        md(
            "## Apprentissage et validation\n\nChaque marqueur correspond à une mesure enregistrée. Les pertes sont propres à chaque architecture. L’échelle logarithmique permet de lire les variations en fin d’entraînement."
        ),
        code(
            "# Époque, perte d’entraînement, perte de validation. None indique une mesure absente.\nhistorique = [\n"
            + points
            + "\n]",
            True,
        ),
        code("""
e, train, val = np.asarray(historique,dtype=float).T
fig,ax=panneau(3.9,1)
for perte,nom,c in [(train,'Entraînement',bleu),(val,'Validation',ambre)]:
    ok=np.isfinite(perte)
    ax.plot(e[ok],perte[ok],'.-',color=c,label=nom,lw=2,ms=7)
i=np.nanargmin(val)
ax.scatter(e[i],val[i],s=105,facecolors='none',edgecolors=encre,zorder=5,label='Minimum de validation')
ax.set(xlabel='Époque',ylabel='Perte · échelle logarithmique',yscale='log')
ax.grid(axis='y',alpha=.18)
ax.legend(frameon=False)
plt.show()
"""),
        md(
            f"**À commenter.** Le minimum observé est de {v:.5f} à l’époque {epoch:g}. {info}".replace(
                f"{v:.5f}", f"{v:.5f}".replace(".", ",")
            )
        ),
    ]


fields = """
def bilan(lignes):
    # Ordre des colonnes : absent, ajouté, manqué, faux, exact.
    tn,fp,fn,faux,juste=np.sum(list(lignes.values()),axis=0)
    return tn,fp,fn,faux,juste
def f1(v):
    tn,fp,fn,faux,juste=v
    return 2*juste/max(1,2*juste+fp+fn+2*faux)
tn,fp,fn,faux,juste=bilan(champs)
assert abs(f1(bilan(champs))-score_publie)<1e-8
fig,(a,b)=panneau(3.9)
matrice(a,[[tn,fp],[fn,faux+juste]],['Absent','Présent'],'Présence du champ')
barres(b,'Qualité des valeurs',['Exactes','Manquantes','Incorrectes','Ajoutées'],[juste,fn,faux,fp],[mer,ambre,bleu,gris])
plt.show()
print(f'{juste} valeurs exactes sur {juste+fn+faux} attendues. Micro-F1 de {f1(bilan(champs)):.2%}.')
"""
detail = """
libelles={'supplier':'Fournisseur','customer':'Client','invoice_number':'N° de facture',
          'date':'Date','currency':'Devise','subtotal':'HT','vat':'TVA','total':'TTC','payment_terms':'Paiement'}
noms=sorted(champs,key=lambda n:f1(champs[n]),reverse=True)
fig,(a,b)=panneau(4.6)
barres(a,'F1 par champ',[libelles[n] for n in noms],[f1(champs[n]) for n in noms],mer,True)
barres(b,'F1 par source',['Synthétique','CORD'],[f1(sources[n]) for n in ['synthetic-ma','cord']],[bleu,ambre],True)
plt.show()
"""


def extract(k):
    name, title, desc = NAMES[k]
    data = E[k]
    m = data["metrics"]
    a = intro(title, desc, k)
    if k in D["history"]:
        a += learning(k)
    elif k != "local":
        a += [
            md(
                "## Protocole\n\nLe moteur préentraîné a été évalué directement, sans ajustement de ses poids dans ce projet. Il n’y a donc aucune courbe d’apprentissage propre à cette expérience. Nous examinons sa sensibilité aux conditions de lecture."
            )
        ]
    split = "test local" if k == "local" else "validation"
    a += [
        md(f"""## Résultats sur {m["pages"]} pages de {split}

| Précision | Rappel | Micro-F1 | Montants exacts | Documents entièrement corrects | Médiane par page |
|---:|---:|---:|---:|---:|---:|
| {pct(m["precision"])} | {pct(m["recall"])} | {pct(m["f1"])} | {pct(m["numeric_accuracy"])} | {pct(m["document_accuracy"])} | {round(m["p50_ms"])} ms |

## Matrice de confusion et erreurs

Une observation correspond à un champ supervisé sur une page. La matrice vérifie sa **présence**. Un TTC lu à 120 au lieu de 150 est présent mais incorrect. Pour le micro-F1 exact, cette erreur compte à la fois comme une valeur attendue manquée et une prédiction erronée. Les champs non supervisés sont exclus."""),
        code(
            "# Chaque ligne contient les absences correctes, ajouts, omissions, valeurs fausses puis valeurs exactes.\nchamps = "
            + literal(data["field"])
            + "\nsources = "
            + literal(data["source"])
            + "\nscore_publie = "
            + repr(m["f1"]),
            True,
        ),
        code(fields),
        md(
            "## Quels champs résistent à l’extraction ?\n\nLes factures synthétiques couvrent neuf champs. Sur les reçus CORD, on contrôle seulement le sous-total, la taxe et le total lorsque les annotations le permettent. Un score global peut masquer une forte différence entre ces populations."
        ),
        code(detail),
    ]
    if k != "local":
        a += [
            md(
                "## Qualité des images synthétiques\n\nLes groupes contiennent des pages différentes. Les écarts sont descriptifs et ne mesurent pas l’effet causal d’une dégradation sur une même facture."
            ),
            code(
                "qualite = "
                + repr({k: v for k, v in data["quality"].items() if k != "cord"})
                + "\neffectif = "
                + repr(D["quality"])
                + """
types={'clean':'Propre','rotated':'Rotation','jpeg':'JPEG','lowres':'Basse résolution','shadow':'Ombre','blur':'Flou'}
fig,ax=panneau(3.3,1)
barres(ax,'Micro-F1 par condition de lecture',[f'{types[t]} · {effectif[t]} pages' for t in types],
       [f1(qualite[t]) for t in types],bleu,True)
plt.show()
"""
            ),
        ]
    v = data["field"]["total"]
    take = {
        "base": "Le passage à Large augmente le micro-F1 de 2,61 points sur ces mêmes pages.",
        "large": "Le modèle Large améliore le micro-F1 de Base de 2,61 points. Le notebook 10 a ensuite servi à l’optimiser sur CPU.",
        "donut": "La génération directe de Donut donne le meilleur taux de montants exacts des six méthodes du rapport 09.",
        "paddle": "C’est le meilleur micro-F1 des six méthodes du rapport 09. Le modèle vision-langage a été mesuré séparément.",
        "vlm": "Ce résultat étend la comparaison du rapport 09. La médiane atteint environ 7,57 secondes par page sur le matériel de cette expérience.",
        "local": "Le micro-F1 de 88 % masque un écart important entre factures synthétiques et reçus réels. Le système complet reste à valider sur des factures marocaines réelles.",
        "structure": "Pour évaluer spécifiquement la structure des tableaux, il faudrait aussi comparer les lignes, cellules et colonnes annotées.",
        "academic": "La comparaison avec Tesseract direct montre un gain de 10,57 points de micro-F1 dans ces conditions.",
        "tesseract": "Le rappel indique combien de valeurs de référence ont été retrouvées. C’est la principale limite de cette configuration.",
    }[k]
    src = f"[Annotations]({link('pages')})"
    if k != "local":
        src += f" · [Prédictions]({link('pred_' + k)})"
    if k in D["history"]:
        src += f" · [Historique]({link(k)})"
    if k == "local":
        src += " · Rapport local dans reports/local-test/metrics.json"
    a += [
        md(
            f"## À dire devant le jury\n\n> Sur cette partition, le système retrouve exactement {v[4]} des {sum(v[2:])} totaux attendus. Il en omet {v[2]} et lit une valeur incorrecte pour {v[3]}. {take}\n\n{src}  \nCalcul des métriques dans research/evaluate.py. Les données intégrées sont agrégées, sans texte intégral des documents."
        )
    ]
    return a


def anomaly(k):
    name, title, desc = AN[k]
    v = D["anomalies"][k]
    m = v["metrics"]
    a = intro(title, desc, k)
    a += [
        md(
            "## Exploration des factures\n\nLe modèle exploite notamment les montants, les écarts HT + TVA − TTC, les champs absents et l’historique du fournisseur. L’évaluation porte sur 82 factures synthétiques de validation, une observation par facture."
        ),
        code(
            "# Chaque paire contient la classe réelle et le score d’anomalie.\nobservations = "
            + repr(v["points"])
            + "\nseuil = "
            + repr(v["threshold"]),
            True,
        ),
        code("""
y,s=np.array(observations).T
fig,(a,b)=panneau()
barres(a,'Factures de validation',['Normales','Anomalies'],[sum(y==0),sum(y==1)],[mer,ambre])
for i,c in enumerate([mer,ambre]):
    b.scatter(np.flatnonzero(y==i),s[y==i],color=c,s=25,alpha=.8)
b.axhline(seuil,color=encre,ls='--',label='Seuil retenu')
b.set_title('Scores par facture',loc='left')
b.set(xlabel='Index de la facture',ylabel='Score')
b.legend(frameon=False)
plt.show()
"""),
    ]
    if k == "autoencoder":
        a += learning("anom")
    else:
        a += [
            md(
                "Cette méthode ne produit pas de série de pertes par époque. On fait varier le seuil pour étudier le compromis entre précision et rappel."
            )
        ]
    a += [
        md(
            f"## Matrice de confusion et courbe précision-rappel\n\nLe seuil est choisi sur cette même validation. Le F1 de **{pct(m['f1'])}** décrit la sélection du seuil et devra être confirmé sur un test indépendant. Les événements simulés correspondent à des anomalies comptables, sans étiquette de fraude réelle."
        ),
        code(
            "f1_rapport = "
            + repr(m["f1"])
            + """
def mesures(t):
    p=s>=t
    vn,fp,fn,vp=[int(sum((y==i)&(p==j))) for i,j in [(0,0),(0,1),(1,0),(1,1)]]
    return [[vn,fp],[fn,vp]],vp/max(vp+fp,1),vp/max(vp+fn,1)
cm,p,r=mesures(seuil)
assert np.isclose(2*p*r/(p+r), f1_rapport)
fig,(a,b)=panneau(4)
matrice(a,cm,['Normale','Anomalie'],'Alertes au seuil retenu')
pr=[mesures(t)[1:] for t in np.unique(s)[::-1]]
b.step([0]+[v[1] for v in pr],[1]+[v[0] for v in pr],where='pre',color=bleu)
b.axhline(y.mean(),ls='--',color=gris,label='Part des anomalies')
b.scatter(r,p,color=ambre,s=70,label='Seuil retenu',zorder=4)
b.set(xlim=(-.03,1.03),ylim=(-.03,1.05),xlabel='Rappel',ylabel='Précision')
b.set_title('Précision et rappel')
b.legend(frameon=False,loc='lower left')
plt.show()
print(f'Précision {p:.2%}   ·   Rappel {r:.2%}   ·   F1 {f1_rapport:.2%}')
"""
        ),
    ]
    fp = sum(y == 0 and s >= v["threshold"] for y, s in v["points"])
    a += [
        md(
            f"## À dire devant le jury\n\n> Les 15 anomalies sont signalées, avec {fp} fausses alertes sur 67 factures normales. "
            + (
                "À ce seuil, toutes les factures déclenchent une alerte. Le rappel seul donne donc une vision trompeuse."
                if fp == 67
                else "La difficulté est de conserver ce rappel tout en limitant le temps de vérification humaine."
            )
            + f"\n\n[Scores]({link('apred')}) · [Seuils]({link('thresholds')}) · [Rapport]({link('amet')})"
            + (f" · [Historique]({link('anom')})" if k == "autoencoder" else "")
            + "  \nCode source dans research/anomaly.py."
        )
    ]
    return a


def overview():
    a = intro(
        "FinDoc AI · Comparer les modèles",
        "Parcours conseillé pour la soutenance. Présenter la répartition des données, comparer les méthodes, puis ouvrir le carnet 04 pour expliquer les courbes et les erreurs de LayoutLMv3 Large.",
        "overview",
    )
    a += [
        md(
            "## Comparaison de validation\n\nLes six premières chaînes proviennent du rapport 09. PP-StructureV3 et PaddleOCR-VL ont été réévalués à partir de leurs prédictions sur les mêmes 230 pages avec le même calcul de micro-F1. Le score numérique porte uniquement sur les montants attendus. Les temps dépendent du matériel utilisé."
        ),
        code(
            "noms = ['Tesseract', 'Tesseract préparé', 'PP-OCRv5', 'Layout Base', 'Layout Large', 'Donut', 'PP-StructureV3', 'PaddleOCR-VL']\nresultats = "
            + repr(
                [
                    [E[k]["metrics"][s] for s in ("f1", "numeric_accuracy", "p50_ms")]
                    for k in [
                        "tesseract",
                        "academic",
                        "paddle",
                        "base",
                        "large",
                        "donut",
                        "structure",
                        "vlm",
                    ]
                ]
            )
            + """
f1,montants,temps=np.array(resultats).T
fig,(a,b)=panneau(4.5)
couleurs=[bleu]*3+[mer]*3+[ambre]*2
barres(a,'Micro-F1 des champs',noms,f1,couleurs,True)
barres(b,'Montants exacts',noms,montants,couleurs,True)
plt.show()
fig,ax=panneau(4,1)
barres(ax,'Médiane par page · millisecondes',noms,[round(t) for t in temps],couleurs)
plt.show()
"""
        ),
        md(
            "## Comment défendre le choix du modèle ?\n\n> PP-OCRv5 obtient 90,16 % de micro-F1 dans la comparaison initiale. La comparaison élargie donne 94,13 % à PaddleOCR-VL, avec une latence médiane de 7,57 s. Donut obtient 88,79 % sur les montants. Nous avons retenu Large parmi les deux variantes LayoutLMv3 pour la seconde lecture locale. Son F1 est supérieur de 2,61 points à celui de Base. La quantification permet ensuite un déploiement sur CPU.\n\n## Détection des anomalies\n\nLes modèles ci-dessous évaluent une autre tâche sur 82 factures synthétiques. Les seuils ont été choisis sur cette validation."
        ),
        code(
            "valeurs = "
            + repr(
                [[D["anomalies"][k]["metrics"][f] for f in ["f1", "fpr"]] for k in AN]
            )
            + """
noms=['Autoencodeur','Isolation Forest','One-Class SVM','Règles']
fig,(a,b)=panneau(3.1)
barres(a,'F1 des alertes',noms,np.array(valeurs)[:,0],mer,True)
barres(b,'Taux de fausses alertes',noms,np.array(valeurs)[:,1],ambre,True)
plt.show()
"""
        ),
        md(
            "## Test local à présenter séparément\n\nLe système Haute précision obtient 88,00 % de micro-F1 sur 230 pages de test, avec 95,53 % sur les factures synthétiques et 32,97 % sur les reçus indonésiens CORD. Les populations et les champs supervisés diffèrent. Les scores de validation ci-dessus ne permettent pas de classer les modèles sur ce test.\n\n[Manifeste des données]("
            + link("prov")
            + ") · [Rapport 09]("
            + link("comp")
            + ") · [Résultats du modèle vision-langage]("
            + link("vl")
            + ")"
        ),
    ]
    return a


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    books = {"00_synthese": ("Synthèse des résultats", overview())}
    for k, (name, title, _) in {**NAMES, **AN}.items():
        books[name] = (title, extract(k) if k in NAMES else anomaly(k))
    # A single kernel avoids repeated start-up. Reset namespace between independent notebooks.
    cells = []
    for name, (title, block) in sorted(books.items()):
        cells.append(code("%reset -f"))
        cells.extend(block)
    all_cells = nb.v4.new_notebook(cells=cells)
    os.environ["IPYTHONDIR"] = str(ROOT / ".runtime" / "jury-ipython")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".runtime" / "jury-runtime")
    client = NotebookClient(
        all_cells, kernel_name="python3", timeout=90, record_timing=False
    )
    client.execute()
    index = [
        "# FinDoc AI · Carnets de soutenance\n",
        "Ouvrir le fichier **visite.html** dans un navigateur pour parcourir les graphiques sans Python. Les fichiers IPYNB contiennent les sorties et leurs données. Chaque carnet peut être ouvert seul dans VS Code, Jupyter ou Colab. Aucun montage Drive ni entraînement n’est requis.\n",
        "Parcours conseillé en cinq minutes • 00 pour comparer, 04 pour expliquer les courbes et la matrice, 10 pour discuter du test réel, 07b pour les alertes.\n",
    ]
    nav = []
    sections = []
    for name, (title, block) in sorted(books.items()):
        book = nb.v4.new_notebook(
            cells=copy.deepcopy(block),
            metadata={
                "kernelspec": {
                    "name": "python3",
                    "display_name": "Python 3",
                    "language": "python",
                }
            },
        )
        index.append(f"- [{name.split('_')[0]} · {title}]({name}.ipynb)")
        nav.append(f'<a href="#{name}">{name.split("_")[0]} · {title}</a>')
        section = [f'<section id="{name}">']
        count = 0
        images = 0
        for cell in book.cells:
            if cell.cell_type == "markdown":
                for line in cell.source.splitlines():
                    if not line or line.startswith("|---"):
                        continue
                    if "](" in line:
                        continue
                    tag = (
                        "h1"
                        if line.startswith("# ")
                        else "h2"
                        if line.startswith("## ")
                        else "blockquote"
                        if line.startswith(">")
                        else "p"
                    )
                    section.append(
                        f"<{tag}>"
                        + html.escape(
                            line.lstrip("#> ")
                            .replace("**", "")
                            .strip("|")
                            .replace("|", " · ")
                        )
                        + f"</{tag}>"
                    )
            else:
                count += 1
                cell.execution_count = count
                for out in cell.outputs:
                    if out.output_type == "stream":
                        if out.name == "stdout":
                            section.append("<p>" + html.escape(out.text) + "</p>")
                        else:
                            print(out.text[:150])
                    elif "image/png" in out.get("data", {}):
                        images += 1
                        section.append(
                            f'<img loading="lazy" alt="{title} · figure {images}" src="data:image/png;base64,'
                            + out.data["image/png"]
                            + '">'
                        )
        assert images >= 2, (name, images)
        section.append('<a href="#sommaire">Retour au sommaire ↑</a></section>')
        sections.extend(section)
        nb.validate(book)
        nb.write(book, OUT / (name + ".ipynb"))
        print(name, images)
    (OUT / "README.md").write_text("\n".join(index) + "\n", "utf8")
    (OUT / "visite.html").write_text(
        """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FinDoc AI · Soutenance</title>
<style>body{background:#eff4f7;margin:auto;max-width:1060px;color:#142c46;font:17px/1.55 system-ui}section,header{margin:24px 8px;padding:4%;background:white;border-radius:14px}h1{margin-top:0;font-size:2em}h2{font-size:1.25em;margin-top:2em}a{color:#06695e}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:10px}nav a{background:#e9f6f4;padding:12px;text-decoration:none;border-radius:6px}img{width:100%}blockquote{border-left:5px solid #08796e;margin:12px 0;padding:16px;background:#eff9f7}footer{position:fixed;bottom:10px;right:12px;background:#142c46;border-radius:10px;padding:8px}footer a{color:white}@media print{section{break-before:page}footer{display:none}}</style>
<header id="sommaire"><h1>FinDoc AI · Soutenance</h1><p>Commencer par la synthèse, puis ouvrir le modèle à expliquer. Toutes les figures sont intégrées.</p><nav>"""
        + "".join(nav)
        + "</nav></header>"
        + "".join(sections)
        + '<footer><a href="#sommaire">Sommaire ↑</a></footer></html>',
        "utf8",
    )


if __name__ == "__main__":
    build()
