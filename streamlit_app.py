from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import local_binary_pattern

from caracteristiques import extraire_v2

DOSSIER = Path(__file__).resolve().parent
EXEMPLE = DOSSIER / "feuille_mais_rouille.jpg"

st.set_page_config(page_title="Maladies des plantes", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1050px; padding-top: 3.5rem;}
.banniere {background: linear-gradient(120deg, #14532d, #16a34a); border-radius: 18px;
           padding: 28px 34px; margin-bottom: 22px;}
.banniere h1 {color: #ffffff; font-size: 2.1rem; margin: 0; padding: 0;}
.banniere p {color: #dcfce7; margin: 8px 0 0 0;}
.carte {border-radius: 14px; padding: 18px 20px; margin-bottom: 14px; color: #052e16;}
.carte.principale {background: #f1f5f9; border-left: 7px solid #64748b;}
.carte.amelioree {background: #dcfce7; border-left: 7px solid #16a34a;}
.carte small {text-transform: uppercase; letter-spacing: .06em; color: #475569; font-weight: 700;}
.carte .plante {font-size: 1rem; margin-top: 6px;}
.carte .etat {font-size: 1.5rem; font-weight: 800; line-height: 1.25;}
</style>
<div class="banniere">
  <h1>🌿 Détection des maladies des plantes</h1>
  <p>Projet de vision par ordinateur · Master IA et Cybersécurité · LBP + SVM</p>
</div>
""", unsafe_allow_html=True)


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


def carte(titre, classe, style):
    plante, _, etat = classe.partition("___")
    saine = etat == "healthy"
    etat = "Feuille saine" if saine else etat.replace("_", " ").strip()
    icone = "✅" if saine else "⚠️"
    st.markdown(f'<div class="carte {style}"><small>{titre}</small>'
                f'<div class="plante">Plante : {plante.replace("_", " ")}</div>'
                f'<div class="etat">{icone} {etat}</div></div>', unsafe_allow_html=True)


with st.sidebar:
    st.header("📊 ")
    st.metric("Accuracy · LBP + SVM", "47,3 %")
    st.metric("Accuracy · Modèle amélioré ( LBP + couleur + HOG ) ", "90,8 %")
    st.caption("38 classes · 17 910 images PlantVillage · 80 % entraînement, 20 % test")
    st.divider()
    st.caption("Les modèles ont appris sur des feuilles détourées sur fond noir. "
               "Une photo avec un fond naturel peut donner un résultat faux. "
               "Ceci n'est pas un diagnostic agricole.")

base, plus = charger()
gauche, droite = st.columns([1, 1], gap="large")

with gauche:
    st.subheader("1. Choisir une feuille")
    fichier = st.file_uploader("Photo d'une feuille (JPG ou PNG)", type=["jpg", "jpeg", "png"])
    exemple = EXEMPLE.exists() and st.toggle("Utiliser l'image d'exemple")

    contenu = None
    if fichier is not None:
        contenu = fichier.getvalue()
    elif exemple:
        contenu = EXEMPLE.read_bytes()

    image = None
    if contenu:
        image = cv2.imdecode(np.frombuffer(contenu, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error("Image illisible.")
        else:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=360)

with droite:
    st.subheader("2. Résultat")
    if image is None:
        st.info("Ajoutez une photo pour obtenir la prédiction.")
    else:
        with st.spinner("Analyse en cours..."):
            a = base["pipeline"].predict(extraire_lbp(image, base["parametres"]).reshape(1, -1))[0]
            b = plus["pipeline"].predict(extraire_v2(image).reshape(1, -1))[0]
        carte("Modèle amélioré · texture + couleur + forme", b, "amelioree")
        carte("Modèle principal · LBP + SVM", a, "principale")
