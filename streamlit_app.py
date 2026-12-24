import hashlib
from html import escape
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import local_binary_pattern

from caracteristiques import extraire_v2

DOSSIER = Path(__file__).resolve().parent
EXEMPLE = DOSSIER / "feuille_mais_rouille.jpg"

st.set_page_config(page_title="PhytoVision", page_icon="🌿", layout="wide")

FEUILLE = ('<svg viewBox="0 0 48 48" width="{t}" height="{t}">'
           '<path d="M10 38C8 22 20 9 41 7C40 27 28 40 10 38Z" fill="#b7ea55" stroke="#12372a" stroke-width="2"/>'
           '<path d="M5 44L32 17M18 31L17 22M25 24L33 25" fill="none" stroke="#12372a" stroke-width="2.4" '
           'stroke-linecap="round"/></svg>')


def html(code):
    st.markdown(code, unsafe_allow_html=True)


# ---------------- Style ----------------
html("""<style>
.stApp, [data-testid="stHeader"] {background:#f6f9f5;}
[data-testid="stSidebar"] {background:#eef4ec; border-right:1px solid #d5e3d5;}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li, .stApp span {color:#17352a;}
[data-testid="stHeader"] * {color:#17352a;}
.block-container {max-width:1180px; padding-top:3.2rem;}
.logo {display:flex; gap:12px; align-items:center; margin-bottom:26px;}
.logo .ic {background:#184c3a; border-radius:12px; padding:6px; line-height:0;}
.logo b {font-size:1.35rem; display:block; line-height:1.1;}
.logo small {font-size:.7rem; font-weight:700; color:#6b8378; letter-spacing:.04em;}
.side, .side * {color:#17352a;}
.side .logo small {color:#6b8378;}
.side .note b {color:#7a5410;}
.stApp strong {color:#17352a;}
[data-testid="stCheckbox"] label > div:first-of-type {outline:1px solid #9bb8a6; border-radius:999px;}
.side h4 {font-size:1rem; margin:18px 0 6px; padding:0; color:#17352a;}
.side div.l {font-size:.85rem; margin:5px 0;}
.side hr {margin:16px 0; border-color:#d5e3d5;}
.note {background:#fff6df; border:1px solid #f0dca6; border-radius:12px; padding:12px 14px; font-size:.85rem; margin-top:18px;}
.note b {color:#7a5410; display:block;}
.hero {background:#184c3a; border-radius:20px; padding:22px 30px; display:flex; gap:22px; align-items:center;}
.hero .ic {background:#2a644e; border:1px solid #6f9a87; border-radius:16px; padding:10px; line-height:0;}
.hero .k {color:#c4ee8a !important; font-size:.75rem; font-weight:800; letter-spacing:.03em;}
.hero .t {color:#fff !important; font-size:2.1rem; font-weight:800; line-height:1.15; margin:6px 0;}
.hero .s {color:#dcebe3 !important; font-size:.9rem;}
.stats {display:grid; grid-template-columns:repeat(4,1fr); gap:18px; margin:20px 0 8px;}
.stat {background:#fff; border:1px solid #d9e6da; border-radius:14px; padding:14px 18px;}
.stat .n {font-size:.82rem; font-weight:700; color:#5c766a;}
.stat .v {font-size:1.7rem; font-weight:800; color:#184c3a;}
.stat .d {font-size:.74rem; color:#6b8378;}
@media (max-width:800px) {.stats {grid-template-columns:repeat(2,1fr);} .hero .t {font-size:1.5rem;}}
[data-testid="stTab"] {padding:8px 22px;}
[data-testid="stTab"][aria-selected="true"] {background:#e4f1e7; border-radius:10px 10px 0 0;}
[class*="st-key-bloc_"] {background:#fff; border:1px solid #d9e6da; border-radius:18px; padding:22px;}
.titre {font-size:1.2rem; font-weight:800;}
.sous {font-size:.82rem; color:#6b8378 !important; margin-bottom:10px;}
[data-testid="stFileUploaderDropzone"] {background:#f8faf7; border:2px dashed #c6d8ca;}
[data-testid="stFileUploaderDropzone"] button {background:#fff; border-color:#c6d8ca;}
[data-testid="stFileUploaderFile"] * {color:#17352a;}
.stButton button {background:#24845c; border:none; border-radius:12px; padding:.75rem; width:100%;}
.stButton button p {color:#fff; font-weight:700;}
.stButton button:hover {background:#1b6b4a;}
.stButton button:disabled {background:#a9c9b9;}
.res {border-radius:14px; padding:16px 20px; margin-bottom:14px; border:2px solid #dbe6db; background:#f8faf7;
      display:flex; justify-content:space-between; align-items:center; gap:12px;}
.res.enrichi {background:#ecf6ee; border-color:#bcdcc4;}
.res .m {font-size:.72rem; font-weight:800; color:#6b8378; text-transform:uppercase;}
.res .e {font-size:1.25rem; font-weight:800; margin:10px 0 6px;}
.res .p {font-size:.88rem;}
.badge {min-width:58px; height:58px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:800;}
.badge.ok {background:#d8ecd9;} .badge.mal {background:#f6ebd8; color:#8a5a10; font-size:1.3rem;}
table.perf {width:100%; border-collapse:collapse;}
table.perf th, table.perf td {padding:9px 12px; border-bottom:1px solid #e2ece2; text-align:left;}
.barre {background:#e8f0e8; border-radius:8px; height:14px; margin:4px 0 12px;}
.barre i {display:block; height:14px; border-radius:8px; background:#24845c;}
.pied {border-top:1px solid #d5e3d5; margin-top:28px; padding-top:14px; font-size:.78rem; color:#6b8378;}
</style>""")

# ---------------- Traduction des classes ----------------
PLANTES = {"Apple": "Pommier", "Blueberry": "Myrtille", "Cherry_(including_sour)": "Cerisier",
           "Corn_(maize)": "Maïs", "Grape": "Vigne", "Orange": "Oranger", "Peach": "Pêcher",
           "Pepper,_bell": "Poivron", "Potato": "Pomme de terre", "Raspberry": "Framboisier",
           "Soybean": "Soja", "Squash": "Courge", "Strawberry": "Fraisier", "Tomato": "Tomate"}
ETATS = {"healthy": "Feuille saine", "Apple_scab": "Tavelure", "Black_rot": "Pourriture noire",
         "Cedar_apple_rust": "Rouille grillagée", "Powdery_mildew": "Oïdium",
         "Cercospora_leaf_spot Gray_leaf_spot": "Cercosporiose (taches grises)", "Common_rust_": "Rouille commune",
         "Northern_Leaf_Blight": "Helminthosporiose", "Esca_(Black_Measles)": "Esca",
         "Leaf_blight_(Isariopsis_Leaf_Spot)": "Brûlure des feuilles",
         "Haunglongbing_(Citrus_greening)": "Huanglongbing (greening)", "Bacterial_spot": "Tache bactérienne",
         "Early_blight": "Alternariose", "Late_blight": "Mildiou", "Leaf_scorch": "Brûlure des feuilles",
         "Leaf_Mold": "Cladosporiose", "Septoria_leaf_spot": "Septoriose",
         "Spider_mites Two-spotted_spider_mite": "Acarien à deux points", "Target_Spot": "Tache cible",
         "Tomato_Yellow_Leaf_Curl_Virus": "Virus des feuilles jaunes en cuillère",
         "Tomato_mosaic_virus": "Virus de la mosaïque"}


@st.cache_resource
def charger():
    return (joblib.load(DOSSIER / "modele_lbp_svm.joblib"),
            joblib.load(DOSSIER / "modele_ameliore.joblib"))


def extraire_lbp(image_bgr, cfg):
    petite = cv2.resize(image_bgr, tuple(cfg["IMG_SIZE"]), interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gris, cfg["P"], cfg["R"], cfg["METHOD"])
    h = np.bincount(lbp.astype(int).ravel(), minlength=cfg["P"] + 2).astype(np.float32)
    return h / h.sum()


def carte(titre, classe, style=""):
    plante, _, etat = classe.partition("___")
    saine = etat == "healthy"
    badge = '<div class="badge ok">OK</div>' if saine else '<div class="badge mal">!</div>'
    html(f'<div class="res {style}"><div><div class="m">{titre}</div>'
         f'<div class="e">{escape(ETATS.get(etat, etat))}</div>'
         f'<div class="p">Plante : {escape(PLANTES.get(plante, plante))}</div></div>{badge}</div>')


# ---------------- Barre latérale ----------------
with st.sidebar:
    html(f'<div class="side"><div class="logo"><div class="ic">{FEUILLE.format(t=30)}</div>a'
         '<div><b>PhytoVision</b><small>PLANT DISEASE LAB</small></div></div>'
         '<h4>Projet de vision par ordinateur</h4><div class="l">Master IA et Cybersécurité</div><hr>'
         '<h4>Jeu de données</h4><div class="l">PlantVillage · feuilles segmentées</div>'
         '<div class="l">38 classes · 17 910 images</div><div class="l">14 328 train · 3 582 test</div><hr>'
         '<h4>Méthodes</h4><div class="l">LBP + SVM RBF</div><div class="l">LBP spatial + HSV + LAB</div>'
         '<div class="l">HOG + PCA + SVM</div>'
         '<div class="note"><b>À savoir</b>Modèles entraînés sur des feuilles détourées sur fond noir.</div></div>')

# ---------------- En-tête ----------------
html(f'<div class="hero"><div class="ic">{FEUILLE.format(t=50)}</div><div>'
     '<div class="k">PROJET DE VISION PAR ORDINATEUR</div>'
     '<div class="t">Détection des maladies<br>des plantes</div>'
     '<div class="s">Extraction de texture LBP et classification SVM.</div></div></div>')

stats = [("Modèle enrichi", "90,76 %", "LBP · couleur · HOG"), ("LBP + svm ", "47,26 %", "Modèle de référence"),
         ("Classes reconnues", "38", "Plantes et maladies"), ("Images utilisées", "17 910", "PlantVillage · 80/20")]
html('<div class="stats">' + "".join(
    f'<div class="stat"><div class="n">{n}</div><div class="v">{v}</div><div class="d">{d}</div></div>'
    for n, v, d in stats) + "</div>")

analyse, performances, methodo = st.tabs(["Analyse de feuille", "Performances", "Méthodologie"])

# ---------------- Onglet 1 : analyse ----------------
with analyse:
    gauche, droite = st.columns(2, gap="medium")
    with gauche, st.container(key="bloc_import"):
        html('<div class="titre">1. Importer une feuille</div>'
             '<div class="sous">Choisissez une image nette au format JPG ou PNG.</div>')
        fichier = st.file_uploader("Ajouter une photo", type=["jpg", "jpeg", "png"])
        exemple = EXEMPLE.exists() and st.toggle("Utiliser l'image d'exemple")
        contenu = fichier.getvalue() if fichier else (EXEMPLE.read_bytes() if exemple else None)
        image = None
        if contenu:
            image = cv2.imdecode(np.frombuffer(contenu, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                st.error("Image illisible.")
            else:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=260)
        cle = hashlib.md5(contenu).hexdigest() if image is not None else None
        if st.button("Analyser la feuille", disabled=image is None, width="stretch"):
            base, plus = charger()
            with st.spinner("Analyse en cours..."):
                a = base["pipeline"].predict(extraire_lbp(image, base["parametres"]).reshape(1, -1))[0]
                b = plus["pipeline"].predict(extraire_v2(image).reshape(1, -1))[0]
            st.session_state["resultat"] = (cle, a, b)
        html('<div class="note"><span>Conseil : feuille isolée sur un fond sombre.</span></div>')

    with droite, st.container(key="bloc_resultat"):
        html('<div class="titre">2. Résultats de l’analyse</div>'
             '<div class="sous">Les deux modèles présentent leur prédiction.</div>')
        res = st.session_state.get("resultat")
        if cle and res and res[0] == cle:
            carte("Modèle enrichi · LBP + couleur + forme", res[2], "enrichi")
            carte("Modèle principal · LBP + SVM", res[1])
            html('<div class="sous">Résultat indicatif, pas un diagnostic agricole.</div>')
        else:
            html('<div class="res"><div class="p">Ajoutez une photo puis cliquez sur « Analyser la feuille ».</div></div>')

# ---------------- Onglet 2 : performances ----------------
with performances, st.container(key="bloc_perf"):
    html('<div class="titre">Comparaison sur 3 582 images de test</div>')
    lignes = [("Accuracy", 47.26, 90.76), ("Precision (macro)", 47.07, 91.07),
              ("Recall (macro)", 47.63, 90.75), ("F1-score (macro)", 46.34, 90.85)]
    fr = lambda v: f"{v:.2f} %".replace(".", ",")
    html('<table class="perf"><tr><th>Métrique</th><th>LBP + SVM</th><th>Modèle enrichi (LBP + couleur + forme)</th></tr>'
         + "".join(f"<tr><td>{n}</td><td>{fr(a)}</td><td><b>{fr(b)}</b></td></tr>" for n, a, b in lignes)
         + "</table><br>")
    for nom, v in [("LBP + SVM", 47.26), ("Modèle enrichi(LBP + couleur + forme)", 90.76)]:
        html(f'<div>{nom} · {fr(v)}</div><div class="barre"><i style="width:{v}%"></i></div>')

# ---------------- Onglet 3 : méthodologie ----------------
with methodo, st.container(key="bloc_methodo"):
    st.markdown("""
**Prétraitement :** redimensionnement à 128 × 128 pixels, conversion en niveaux de gris pour le LBP.

**Modèle principal :** LBP (P = 8, R = 1, *uniform*), histogramme de 10 valeurs, StandardScaler, SVM RBF (C = 10).

**Modèle enrichi :** LBP à deux échelles sur une grille 4 × 4, couleur HSV et LAB, HOG, PCA (300), SVM RBF.

**Évaluation :** séparation stratifiée 80 % / 20 %, `random_state = 42`.

**Limites :** images prises sur fond noir dans des conditions contrôlées ; les résultats sur des photos de terrain seraient probablement plus faibles.
""")

html('<div class="pied">PhytoVision · Classification des maladies des plantes par LBP et SVM</div>')
