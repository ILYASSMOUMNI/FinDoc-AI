"""Build the eleven real notebooks and the exact, allowlisted source handoff."""

import json
import zipfile
from pathlib import Path
from textwrap import indent

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab"
COLAB_INTERFACE = 1
STAGES = [
    (
        "gpu_environment_validation",
        "Validation de l’environnement GPU",
        "Aucun carnet préalable. Vérifier la mémoire CUDA, la précision mixte et une passe avant/arrière avant de réserver du temps d’entraînement.",
    ),
    (
        "dataset_preparation_and_validation",
        "Construction du corpus",
        "Après 00. Rendre les factures avec leurs annotations spatiales, importer les sources autorisées et isoler les familles de documents avant tout ajustement. Examiner les effectifs réels et synthétiques par partition.",
    ),
    (
        "advanced_ocr_benchmark",
        "Comparaison des moteurs OCR",
        "Après 01. Comparer chaque moteur sur les mêmes pages. CER et WER mesurent des distances d’édition sur la transcription annotée. Les blocs de tableaux et leurs coordonnées sont conservés pour l’analyse d’erreurs. Les métriques CORD ont une référence partielle.",
    ),
    (
        "layoutlmv3_base_training",
        "Extraction multimodale avec LayoutLMv3 Base",
        "Après 01 et 02. Associer le premier sous-mot à son entité BIO. Les fenêtres se chevauchent mais chaque mot ne contribue qu’une fois à la perte. La validation de bout en bout utilise les sorties OCR mesurées.",
    ),
    (
        "layoutlmv3_large_training",
        "Comparaison avec LayoutLMv3 Large",
        "Après 01 et 02. Conserver la partition et les conditions d’évaluation de Base. Mesurer le gain de précision face au coût mémoire sur la même distribution de documents.",
    ),
    (
        "donut_finetuning",
        "Génération structurée avec Donut",
        "Après 01. Apprendre à prédire les champs sous forme de JSON depuis l’image. Évaluer les valeurs manquantes, inventées et numériques, ainsi que les générations invalides. Les montants générés passent ensuite par un contrôle indépendant dans l’application.",
    ),
    (
        "hyperparameter_optimization",
        "Recherche contrôlée des hyperparamètres",
        "Après 01 et 02 pour LayoutLM. Optuna explore un sous-ensemble de train et de validation, avec élagage sur la perte et classement par micro-F1 des champs. Reporter le meilleur essai dans un entraînement complet via USE_HPO.",
    ),
    (
        "anomaly_autoencoder_training",
        "Détection d’anomalies comptables",
        "Après 01. Les historiques utilisent uniquement les transactions antérieures de la même partition. Comparer règles, forêt d’isolation, SVM à une classe et erreur de reconstruction. Les étiquettes synthétiques décrivent ici des écarts arithmétiques.",
    ),
    (
        "multimodal_vlm_experiment",
        "Étude expérimentale de PaddleOCR-VL",
        "Après 01. Mesurer la lecture multilingue et la structure des pages par le modèle publié. Examiner les champs extraits, les blocs, la mémoire, la latence et la précision par langue avant de justifier une adaptation.",
    ),
    (
        "model_comparison_and_evaluation",
        "Comparaison appariée et front de Pareto",
        "Après 02 et les expériences sélectionnées en 03–05 ou 08. Choisir les candidats sur validation, documenter les critères puis geler la sélection. Le test réel sert à l’évaluation finale. Comparer les cohortes par langue, source et dégradation.",
    ),
    (
        "model_export_and_optimization",
        "Export ONNX et mesure CPU",
        "Après 09 sur validation. Sélectionner le modèle LayoutLMv3 au meilleur micro-F1 des champs dans le régime choisi, ou indiquer explicitement un autre candidat. Conserver sa référence originale et mesurer PyTorch, ONNX Runtime et INT8 sur les mêmes pages.",
    ),
]


def cell(kind, source):
    r = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(True))
    if kind == "code":
        r.update(outputs=[], execution_count=None)
    return r


def archive():
    path = OUT / "findoc-source.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        files = [
            ROOT / "pyproject.toml",
            *sorted((ROOT / "findoc").glob("*.py")),
            *sorted((ROOT / "findoc" / "static").glob("*")),
            *sorted((ROOT / "research").glob("*.py")),
        ]
        for f in files:
            info = zipfile.ZipInfo(
                f.relative_to(ROOT).as_posix(), date_time=(2025, 1, 1, 0, 0, 0)
            )
            z.writestr(info, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        for stage in range(len(STAGES)):
            info = zipfile.ZipInfo(f"colab/setup-{stage:02}.py")
            z.writestr(
                info, environment_setup(stage), compress_type=zipfile.ZIP_DEFLATED
            )
        z.writestr(
            zipfile.ZipInfo("colab/interface.json"),
            json.dumps({"version": COLAB_INTERFACE}),
        )


COMMON = """from google.colab import drive
from pathlib import Path
import hashlib, io, json, os, shutil, subprocess, sys, zipfile
drive.mount('/content/drive')
HOME = Path('/content/drive/MyDrive/FinDocAI')
DATASET = 'ma-cord-v1'
RUN_ID = 'comparaison-v1'
# Changer l'identifiant pour une nouvelle configuration expérimentale.
CONFIG = dict(home=str(HOME), dataset=DATASET, run_id=RUN_ID, seed=41)
"""
OPTIONS = {
    1: "CONFIG.update(count=500, arabic=False, include_cord=True, sroie=None, funsd=None, decisions=None)",
    2: "CONFIG.update(engines=['tesseract','academic','paddle','structure'], split='validation', final_frozen=False, gpu=True)",
    3: "CONFIG.update(regime='mixed', ocr='tesseract', use_hpo=False, training=dict(epochs=10, patience=2, effective_batch=32, seed=41))",
    4: "CONFIG.update(regime='mixed', ocr='tesseract', use_hpo=False, training=dict(epochs=10, patience=2, effective_batch=32, seed=41))",
    5: "CONFIG.update(regime='mixed', use_hpo=False, training=dict(epochs=10, patience=2, effective_batch=32, seed=41))",
    6: "CONFIG.update(hpo_model='layout-base', regime='mixed', ocr='tesseract', trials=4, budget_minutes=90, trial_pages=160, trial_validation=40)",
    7: "CONFIG.update(epochs=60, split='validation', final_frozen=False)",
    8: "CONFIG.update(split='validation', final_frozen=False, gpu=True)",
    9: "CONFIG.update(compare_engines=['tesseract','academic','paddle'], compare_models=['layout-base','layout-large','donut'], compare_regimes=['mixed'], ocr='tesseract', routing_policies={}, split='validation', final_frozen=False)\nCONFIG.update(rag_benchmark=False, rag_models=['intfloat/multilingual-e5-small','BAAI/bge-m3'], reranker='BAAI/bge-reranker-v2-m3')",
    10: """CONFIG.update(selected_model=None, regime='mixed', ocr='tesseract', split='validation', final_frozen=False)
# Indiquer 'layout-base' ou 'layout-large' pour choisir manuellement.
if CONFIG['selected_model'] is None:
    comparison_path = HOME/'experiments'/DATASET/RUN_ID/'09'/'validation'/'comparison.json'
    if not comparison_path.is_file():
        raise FileNotFoundError(f'Exécutez le carnet 09 sur validation. Rapport attendu : {comparison_path}')
    scores = json.loads(comparison_path.read_text(encoding='utf8'))['models']
    candidates = {}
    for name in ('layout-base', 'layout-large'):
        metrics = scores.get(f"{name}-{CONFIG['regime']}", {})
        if isinstance(metrics.get('f1'), (int, float)):
            candidates[name] = metrics['f1']
    if not candidates:
        raise ValueError(f"Aucun candidat LayoutLMv3 avec un F1 mesuré pour le régime {CONFIG['regime']}.")
    CONFIG['selected_model'] = max(candidates, key=candidates.get)
    print(f"Modèle retenu sur validation (micro-F1) : {CONFIG['selected_model']} ({candidates[CONFIG['selected_model']]:.4f})")
elif CONFIG['selected_model'] not in ('layout-base', 'layout-large'):
    raise ValueError("selected_model doit être 'layout-base' ou 'layout-large'.")
""",
}


def install(stage):
    code = """HOME.mkdir(parents=True, exist_ok=True)
bundle = HOME/'findoc-source.zip'
if not bundle.is_file():
    raise FileNotFoundError(f'Importer findoc-source.zip dans {HOME}.')
source_bytes = bundle.read_bytes()
source_sha = hashlib.sha256(source_bytes).hexdigest()
if CONFIG.get('source_sha256') and CONFIG['source_sha256'].lower() != source_sha:
    raise ValueError(f'SHA-256 reçu : {source_sha}. Vérifiez la version épinglée de findoc-source.zip.')
src = Path('/content')/('findoc-src-'+source_sha[:12])
with zipfile.ZipFile(io.BytesIO(source_bytes)) as z:
    setup_name = f'colab/setup-{stage:02}.py'
    if 'colab/interface.json' not in z.namelist():
        raise ValueError('Archive antérieure au lanceur actuel. Importez le ZIP mis à jour dans FinDocAI.')
    if json.loads(z.read('colab/interface.json')) != {'version': INTERFACE} or setup_name not in z.namelist():
        raise ValueError('Cette archive nécessite une autre version du notebook Colab.')
    src.mkdir(exist_ok=True)
    z.extractall(src)
print(f'Archive active SHA-256 : {source_sha}', flush=True)
os.chdir(src)
def cmd(*args, show=False, log=None):
    from collections import deque
    tail = deque(maxlen=120)
    p = subprocess.Popen(list(map(str,args)), env={**os.environ, 'MPLBACKEND': 'Agg'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    from contextlib import nullcontext
    with (log.open('w',encoding='utf8',buffering=1) if log else nullcontext()) as stream:
        for line in p.stdout:
            tail.append(line)
            if stream: stream.write(line)
            if show: print(line, end='',flush=True)
    if p.wait():
        print(''.join(tail))
        raise subprocess.CalledProcessError(p.returncode, args)
setup = src/setup_name
exec(compile(setup.read_bytes(), str(setup), 'exec'))
"""
    return f"stage = {stage}\nINTERFACE = {COLAB_INTERFACE}\n" + code


def environment_setup(stage):
    code = """envdir=Path('/content')/('findoc-env-'+FLAVOR)
if not (envdir/'bin/python').exists():
    cmd(sys.executable,'-m','pip','install','-q','uv==0.8.22')
    uv = shutil.which('uv')
    if not uv: raise RuntimeError('Commande uv introuvable après installation')
    cmd(uv,'venv','--python','3.11','--managed-python','--seed',envdir)
PY=envdir/'bin/python'
def pip(*args):
    cmd(PY,'-m','pip','install','--disable-pip-version-check',*args)
"""
    paddle = stage in (2, 8)
    flavor = {1: "dataset-v1", 2: "paddle-v3", 8: "paddle-vl-v1", 10: "onnx-v1"}.get(
        stage, "torch-v2"
    )
    code = f"FLAVOR = '{flavor}'\n" + code
    packages = ""
    if stage in (1, 2, 8, 9):
        packages += "cmd('apt-get','-qq','update')\ncmd('apt-get','-qq','install','-y','fonts-dejavu-core','libgl1','libgomp1','tesseract-ocr','tesseract-ocr-fra','tesseract-ocr-eng','tesseract-ocr-ara','tesseract-ocr-ind','tesseract-ocr-msa')\n"
    packages += "pip('numpy==1.26.4','Pillow==11.3.0','opencv-python-headless==4.10.0.84','pypdfium2==4.30.1','psutil==6.1.1','matplotlib==3.9.4','rapidfuzz==3.12.2')\n"
    if paddle:
        packages += "pip('paddlepaddle-gpu==3.2.1','--index-url','https://www.paddlepaddle.org.cn/packages/stable/cu126/')\n"
        vlm_pins = (
            ",'numpy==1.26.4','sentencepiece==0.2.0','protobuf==6.33.6'"
            if stage == 8
            else ""
        )
        packages += f"pip('paddleocr[doc-parser]==3.3.2','paddlex[ocr]==3.3.10','nvidia-ml-py'{vlm_pins})\n"
        if stage == 8:
            packages += "pip('https://paddle-whl.bj.bcebos.com/nightly/cu126/safetensors/safetensors-0.6.2.dev0-cp38-abi3-linux_x86_64.whl')\n"
    elif stage == 1:
        packages += "pip('datasets==3.6.0')\n"
    else:
        packages += "pip('torch==2.6.0','torchvision==0.21.0','--index-url','https://download.pytorch.org/whl/cu124')\npip('transformers==4.49.0','accelerate==1.4.0','sentencepiece==0.2.0','protobuf<6','scikit-learn==1.6.1','optuna==4.2.1','mlflow==2.22.2','SQLAlchemy==2.0.40','alembic==1.15.2','nvidia-ml-py')\n"
        if stage == 10:
            packages += "pip('onnx==1.17.0','onnxruntime==1.20.1')\n"
        if stage == 9:
            packages += (
                "if CONFIG.get('rag_benchmark'): pip('sentence-transformers==3.4.1')\n"
            )
    code += """recipe = hashlib.sha256(setup.read_bytes() + bytes([bool(CONFIG.get('rag_benchmark'))])).hexdigest()
ready = envdir/('ready-'+recipe)
if not ready.is_file():
"""
    code += indent(packages + "cmd(PY,'-m','pip','check')\nready.touch()\n", "    ")
    code += "if shutil.which('nvidia-smi'): cmd('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv',show=True)\nelse: print('CPU')\n"
    if stage == 2:
        code += "cmd(PY,'-m','research.paddle_compat')\n"
    if stage == 8:
        code += """cmd(PY,'-c','import numpy as np; from sentencepiece import sentencepiece_model_pb2; sentencepiece_model_pb2.ModelProto(); assert np.__version__ == "1.26.4"; print("PaddleOCR-VL: NumPy", np.__version__, "and tokenizer OK")',show=True)\n"""
    return code


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    archive()
    for stage, (slug, title, intro) in enumerate(STAGES):
        stem = f"{stage:02}_{slug}"
        cells = [
            cell(
                "markdown",
                f"# FinDoc AI · {title}\n\n{intro}\n\nCe carnet enregistre ses résultats dans votre Drive après le montage autorisé. Les chemins sont recréés indépendamment dans chaque runtime.",
            ),
            cell(
                "markdown",
                "## Configuration de l’expérience\n\nModifier uniquement cette cellule pour changer de corpus, de régime ou de budget. Conserver les mêmes identifiants pour reprendre une interruption.",
            ),
            cell("code", COMMON + OPTIONS.get(stage, "")),
            cell(
                "markdown",
                "## Environnement isolé\n\nLe carnet vérifie l’archive source, installe les versions compatibles et affiche le matériel réellement alloué. Une erreur de compatibilité interrompt l’exécution avant le calcul.",
            ),
            cell("code", install(stage)),
            cell(
                "markdown",
                "## Exécution et sauvegarde\n\nLes données, les expériences et les reprises sont séparées dans Drive. Les modèles de documents conservent leurs deux derniers points de reprise utiles et rechargent les meilleurs poids de validation.",
            ),
            cell(
                "code",
                f"""stage = {stage}
config_path=src/f'config-{{stage:02}}.json'
config_path.write_text(json.dumps(CONFIG),encoding='utf8')
folder=HOME/'experiments'/DATASET/RUN_ID/f'{{stage:02}}'
folder.mkdir(parents=True,exist_ok=True)
print('Journal de cette exécution :', folder/'execution.log',flush=True)
cmd(PY,'-u','-m','research.colab_tasks',stage,config_path,show=True,log=folder/'execution.log')
report=json.loads((folder/'result.json').read_text('utf8'))
print(json.dumps(report,ensure_ascii=False,indent=2)[:8000])""",
            ),
            cell(
                "markdown",
                "## Résultats et restitution\n\nInspecter le graphique et les exemples d’erreurs. Télécharger le carnet exécuté via Fichier, puis transmettre les sorties indiquées dans COLAB_GUIDE.md. Les points de reprise restent dans Drive.",
            ),
            cell("code", visual(stage)),
        ]
        nb = dict(
            nbformat=4,
            nbformat_minor=5,
            metadata={
                "kernelspec": dict(name="python3", display_name="Python 3"),
                "language_info": {"name": "python"},
                "colab": {"name": stem + ".ipynb"},
            },
            cells=cells,
        )
        for i, c in enumerate(cells):
            c["id"] = f"findoc-{stage:02}-{i:02}"
        (OUT / (stem + ".ipynb")).write_text(
            json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
        )


def visual(s):
    pre = "import matplotlib.pyplot as plt\n"
    if s in (3, 4, 5):
        n = {3: "layout-base", 4: "layout-large", 5: "donut"}[s]
        return (
            "from IPython.display import Image, display\ndisplay(Image(filename=str(folder.parent/'models'/CONFIG['regime']/'"
            + n
            + "'/ 'export'/'loss.png')))"
        )
    if s in (9, 10):
        path = (
            "folder/CONFIG['split']"
            if s == 9
            else "folder/(CONFIG['selected_model']+'-'+CONFIG['split'])"
        )
        return (
            "from IPython.display import Image, display\ndisplay(Image(filename=str(("
            + path
            + ")/'pareto.png')))"
        )
    if s == 7:
        return "from IPython.display import Image, display\ndisplay(Image(filename=str(folder/'anomaly'/'export'/'loss.png')))"
    if s in (2, 8):
        expr = "{k:v['p50_ms'] for k,v in report.items()}"
        y = "Latence médiane (ms)"
    elif s == 0:
        expr = "{'Disponible':report['hardware']['free_gib'],'Totale':report['hardware']['total_gib']}"
        y = "Mémoire GPU (Gio)"
    elif s == 1:
        expr = "report['pages']"
        y = "Pages retenues"
    else:
        expr = "{'Meilleur essai':report['validation_f1']}"
        y = "Micro-F1 de validation"
    return (
        pre
        + f"series={expr}\nplt.bar(list(series),list(series.values())); plt.ylabel('{y}'); plt.tight_layout()\nplt.savefig(folder/'figure.png'); plt.show()"
    )


if __name__ == "__main__":
    build()
