from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import local_binary_pattern

from caracteristiques import extraire_v2

DOSSIER = Path(__file__).resolve().parent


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


def lisible(nom):
    plante, _, etat = nom.partition("___")
    etat = "feuille saine" if etat == "healthy" else etat.replace("_", " ")
    return f"{plante.replace('_', ' ')} : {etat}"


st.title("Détection des maladies des plantes")
st.write("Projet Master IA et Cybersécurité. Les meilleures images sont des feuilles détourées "
         "sur fond noir. Résultat indicatif, pas un diagnostic agricole.")

base, plus = charger()
fichier = st.file_uploader("Photo d'une feuille", type=["jpg", "jpeg", "png"])

if fichier is not None:
    image = cv2.imdecode(np.frombuffer(fichier.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Image illisible.")
    else:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=300)
        a = base["pipeline"].predict(extraire_lbp(image, base["parametres"]).reshape(1, -1))[0]
        b = plus["pipeline"].predict(extraire_v2(image).reshape(1, -1))[0]
        st.info(f"Modèle principal (LBP + SVM) : {lisible(a)}")
        st.success(f"Modèle amélioré : {lisible(b)}")
