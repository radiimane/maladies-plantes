import hashlib
2
from html import escape
3
from pathlib import Path
4

5
import cv2
6
import joblib
7
import numpy as np
8


import streamlit as st
9
from skimage.feature import local_binary_pattern
10

11
from caracteristiques import extraire_v2
12

13
DOSSIER = Path(__file__).resolve().parent
14
EXEMPLE = DOSSIER / "feuille_mais_rouille.jpg"
15

16
st.set_page_config(page_title="PhytoVision", page_icon="🌿", layout="wide")
17

18
FEUILLE = ('<svg viewBox="0 0 48 48" width="{t}" height="{t}">'
19
           '<path d="M10 38C8 22 20 9 41 7C40 27 28 40 10 38Z" fill="#b7ea55" stroke="#12372a" stroke-width="2"/>'
20
           '<path d="M5 44L32 17M18 31L17 22M25 24L33 25" fill="none" stroke="#12372a" stroke-width="2.4" '
21
           'stroke-linecap="round"/></svg>')
22

23

24
def html(code):
25
    st.markdown(code, unsafe_allow_html=True)
26

27

28
# ---------------- Style ----------------
29
html("""<style>
30
.stApp, [data-testid="stHeader"] {background:#f6f9f5;}
31
[data-testid="stSidebar"] {background:#eef4ec; border-right:1px solid #d5e3d5;}
32
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li, .stApp span {color:#17352a;}
33
[data-testid="stHeader"] * {color:#17352a;}
34
.block-container {max-width:1180px; padding-top:3.2rem;}
35
.logo {display:flex; gap:12px; align-items:center; margin-bottom:26px;}
36
.logo .ic {background:#184c3a; border-radius:12px; padding:6px; line-height:0;}
37
.logo b {font-size:1.35rem; display:block; line-height:1.1;}
38
.logo small {font-size:.7rem; font-weight:700; color:#6b8378; letter-spacing:.04em;}
39
.side, .side * {color:#17352a;}
40
.side .logo small {color:#6b8378;}
41
.side .note b {color:#7a5410;}
42
.stApp strong {color:#17352a;}
43
[data-testid="stCheckbox"] label > div:first-of-type {outline:1px solid #9bb8a6; border-radius:999px;}
44
.side h4 {font-size:1rem; margin:18px 0 6px; padding:0; color:#17352a;}
45
.side div.l {font-size:.85rem; margin:5px 0;}
46
.side hr {margin:16px 0; border-color:#d5e3d5;}
47
.note {background:#fff6df; border:1px solid #f0dca6; border-radius:12px; padding:12px 14px; font-size:.85rem; margin-top:18px;}
48
.note b {color:#7a5410; display:block;}
49
.hero {background:#184c3a; border-radius:20px; padding:22px 30px; display:flex; gap:22px; align-items:center;}
50
.hero .ic {background:#2a644e; border:1px solid #6f9a87; border-radius:16px; padding:10px; line-height:0;}
51
.hero .k {color:#c4ee8a !important; font-size:.75rem; font-weight:800; letter-spacing:.03em;}
52
.hero .t {color:#fff !important; font-size:2.1rem; font-weight:800; line-height:1.15; margin:6px 0;}
53
.hero .s {color:#dcebe3 !important; font-size:.9rem;}
54
.stats {display:grid; grid-template-columns:repeat(4,1fr); gap:18px; margin:20px 0 8px;}
55
.stat {background:#fff; border:1px solid #d9e6da; border-radius:14px; padding:14px 18px;}
56
.stat .n {font-size:.82rem; font-weight:700; color:#5c766a;}
57
.stat .v {font-size:1.7rem; font-weight:800; color:#184c3a;}
58
.stat .d {font-size:.74rem; color:#6b8378;}
59
@media (max-width:800px) {.stats {grid-template-columns:repeat(2,1fr);} .hero .t {font-size:1.5rem;}}
60
[data-testid="stTab"] {padding:8px 22px;}
61
[data-testid="stTab"][aria-selected="true"] {background:#e4f1e7; border-radius:10px 10px 0 0;}
62
[class*="st-key-bloc_"] {background:#fff; border:1px solid #d9e6da; border-radius:18px; padding:22px;}
63
.titre {font-size:1.2rem; font-weight:800;}
64
.sous {font-size:.82rem; color:#6b8378 !important; margin-bottom:10px;}
65
[data-testid="stFileUploaderDropzone"] {background:#f8faf7; border:2px dashed #c6d8ca;}
66
[data-testid="stFileUploaderDropzone"] button {background:#fff; border-color:#c6d8ca;}
67
[data-testid="stFileUploaderFile"] * {color:#17352a;}
68
.stButton button {background:#24845c; border:none; border-radius:12px; padding:.75rem; width:100%;}
69
.stButton button p {color:#fff; font-weight:700;}
70
.stButton button:hover {background:#1b6b4a;}
71
.stButton button:disabled {background:#a9c9b9;}
72
.res {border-radius:14px; padding:16px 20px; margin-bottom:14px; border:2px solid #dbe6db; background:#f8faf7;
73
      display:flex; justify-content:space-between; align-items:center; gap:12px;}
74
.res.enrichi {background:#ecf6ee; border-color:#bcdcc4;}
75
.res .m {font-size:.72rem; font-weight:800; color:#6b8378; text-transform:uppercase;}
76
.res .e {font-size:1.25rem; font-weight:800; margin:10px 0 6px;}
77
.res .p {font-size:.88rem;}
78
.badge {min-width:58px; height:58px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:800;}
79
.badge.ok {background:#d8ecd9;} .badge.mal {background:#f6ebd8; color:#8a5a10; font-size:1.3rem;}
80
table.perf {width:100%; border-collapse:collapse;}
81
table.perf th, table.perf td {padding:9px 12px; border-bottom:1px solid #e2ece2; text-align:left;}
82
.barre {background:#e8f0e8; border-radius:8px; height:14px; margin:4px 0 12px;}
83
.barre i {display:block; height:14px; border-radius:8px; background:#24845c;}
84
.pied {border-top:1px solid #d5e3d5; margin-top:28px; padding-top:14px; font-size:.78rem; color:#6b8378;}
85
</style>""")
86

87
# ---------------- Traduction des classes ----------------
88
PLANTES = {"Apple": "Pommier", "Blueberry": "Myrtille", "Cherry_(including_sour)": "Cerisier",
89
           "Corn_(maize)": "Maïs", "Grape": "Vigne", "Orange": "Oranger", "Peach": "Pêcher",
90
           "Pepper,_bell": "Poivron", "Potato": "Pomme de terre", "Raspberry": "Framboisier",
91
           "Soybean": "Soja", "Squash": "Courge", "Strawberry": "Fraisier", "Tomato": "Tomate"}
92
ETATS = {"healthy": "Feuille saine", "Apple_scab": "Tavelure", "Black_rot": "Pourriture noire",
93
         "Cedar_apple_rust": "Rouille grillagée", "Powdery_mildew": "Oïdium",
94
         "Cercospora_leaf_spot Gray_leaf_spot": "Cercosporiose (taches grises)", "Common_rust_": "Rouille commune",
95
         "Northern_Leaf_Blight": "Helminthosporiose", "Esca_(Black_Measles)": "Esca",
96
         "Leaf_blight_(Isariopsis_Leaf_Spot)": "Brûlure des feuilles",
97
         "Haunglongbing_(Citrus_greening)": "Huanglongbing (greening)", "Bacterial_spot": "Tache bactérienne",
98
         "Early_blight": "Alternariose", "Late_blight": "Mildiou", "Leaf_scorch": "Brûlure des feuilles",
99
         "Leaf_Mold": "Cladosporiose", "Septoria_leaf_spot": "Septoriose",
100
         "Spider_mites Two-spotted_spider_mite": "Acarien à deux points", "Target_Spot": "Tache cible",
101
         "Tomato_Yellow_Leaf_Curl_Virus": "Virus des feuilles jaunes en cuillère",
102
         "Tomato_mosaic_virus": "Virus de la mosaïque"}
103

104

105
@st.cache_resource
106
def charger():
107
    return (joblib.load(DOSSIER / "modele_lbp_svm.joblib"),
108
            joblib.load(DOSSIER / "modele_ameliore.joblib"))
109

110

111
def extraire_lbp(image_bgr, cfg):
112
    petite = cv2.resize(image_bgr, tuple(cfg["IMG_SIZE"]), interpolation=cv2.INTER_AREA)
113
    gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)
114
    lbp = local_binary_pattern(gris, cfg["P"], cfg["R"], cfg["METHOD"])
115
    h = np.bincount(lbp.astype(int).ravel(), minlength=cfg["P"] + 2).astype(np.float32)
116
    return h / h.sum()
117

118

119
def carte(titre, classe, style=""):
120
    plante, _, etat = classe.partition("___")
121
    saine = etat == "healthy"
122
    badge = '<div class="badge ok">OK</div>' if saine else '<div class="badge mal">!</div>'
123
    html(f'<div class="res {style}"><div><div class="m">{titre}</div>'
124
         f'<div class="e">{escape(ETATS.get(etat, etat))}</div>'
125
         f'<div class="p">Plante : {escape(PLANTES.get(plante, plante))}</div></div>{badge}</div>')
126

127

128
# ---------------- Barre latérale ----------------
129
with st.sidebar:
130
    html(f'<div class="side"><div class="logo"><div class="ic">{FEUILLE.format(t=30)}</div>'
131
         '<div><b>PhytoVision</b><small>PLANT DISEASE LAB</small></div></div>'
132
         '<h4>Projet de vision par ordinateur</h4><div class="l">Master IA et Cybersécurité</div><hr>'
133
         '<h4>Jeu de données</h4><div class="l">PlantVillage · feuilles segmentées</div>'
134
         '<div class="l">38 classes · 17 910 images</div><div class="l">14 328 train · 3 582 test</div><hr>'
135
         '<h4>Méthodes</h4><div class="l">LBP + SVM RBF</div><div class="l">LBP spatial + HSV + LAB</div>'
136
         '<div class="l">HOG + PCA + SVM</div>'
137
         '<div class="note"><b>À savoir</b>Modèles entraînés sur des feuilles détourées sur fond noir.</div></div>')
138

139
# ---------------- En-tête ----------------
140
html(f'<div class="hero"><div class="ic">{FEUILLE.format(t=50)}</div><div>'
141
     '<div class="k">PROJET DE VISION PAR ORDINATEUR</div>'
142
     '<div class="t">Détection des maladies<br>des plantes</div>'
143
     '<div class="s">Extraction de texture LBP et classification SVM.</div></div></div>')
144

145
stats = [("Modèle enrichi", "90,76 %", "LBP · couleur · HOG"), ("LBP seul", "47,26 %", "Modèle de référence"),
146
         ("Classes reconnues", "38", "Plantes et maladies"), ("Images utilisées", "17 910", "PlantVillage · 80/20")]
147
html('<div class="stats">' + "".join(
148
    f'<div class="stat"><div class="n">{n}</div><div class="v">{v}</div><div class="d">{d}</div></div>'
149
    for n, v, d in stats) + "</div>")
150

151
analyse, performances, methodo = st.tabs(["Analyse de feuille", "Performances", "Méthodologie"])
152

153
# ---------------- Onglet 1 : analyse ----------------
154
with analyse:
155
    gauche, droite = st.columns(2, gap="medium")
156
    with gauche, st.container(key="bloc_import"):
157
        html('<div class="titre">1. Importer une feuille</div>'
158
             '<div class="sous">Choisissez une image nette au format JPG ou PNG.</div>')
159
        fichier = st.file_uploader("Ajouter une photo", type=["jpg", "jpeg", "png"])
160
        exemple = EXEMPLE.exists() and st.toggle("Utiliser l'image d'exemple")
161
        contenu = fichier.getvalue() if fichier else (EXEMPLE.read_bytes() if exemple else None)
162
        image = None
163
        if contenu:
164
            image = cv2.imdecode(np.frombuffer(contenu, np.uint8), cv2.IMREAD_COLOR)
165
            if image is None:
166
                st.error("Image illisible.")
167
            else:
168
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=260)
169
        cle = hashlib.md5(contenu).hexdigest() if image is not None else None
170
        if st.button("Analyser la feuille", disabled=image is None, width="stretch"):
171
            base, plus = charger()
172
            with st.spinner("Analyse en cours..."):
173
                a = base["pipeline"].predict(extraire_lbp(image, base["parametres"]).reshape(1, -1))[0]
174
                b = plus["pipeline"].predict(extraire_v2(image).reshape(1, -1))[0]
175
            st.session_state["resultat"] = (cle, a, b)
176
        html('<div class="note"><span>Conseil : feuille isolée sur un fond sombre.</span></div>')
177

178
    with droite, st.container(key="bloc_resultat"):
179
        html('<div class="titre">2. Résultats de l’analyse</div>'
180
             '<div class="sous">Les deux modèles présentent leur prédiction.</div>')
181
        res = st.session_state.get("resultat")
182
        if cle and res and res[0] == cle:
183
            carte("Modèle enrichi · LBP + couleur + forme", res[2], "enrichi")
184
            carte("Modèle principal · LBP + SVM", res[1])
185
            html('<div class="sous">Résultat indicatif, pas un diagnostic agricole.</div>')
186
        else:
187
            html('<div class="res"><div class="p">Ajoutez une photo puis cliquez sur « Analyser la feuille ».</div></div>')
188

189
# ---------------- Onglet 2 : performances ----------------
190
with performances, st.container(key="bloc_perf"):
191
    html('<div class="titre">Comparaison sur 3 582 images de test</div>')
192
    lignes = [("Accuracy", 47.26, 90.76), ("Precision (macro)", 47.07, 91.07),
193
              ("Recall (macro)", 47.63, 90.75), ("F1-score (macro)", 46.34, 90.85)]
194
    fr = lambda v: f"{v:.2f} %".replace(".", ",")
195
    html('<table class="perf"><tr><th>Métrique</th><th>LBP + SVM</th><th>Modèle enrichi</th></tr>'
196
         + "".join(f"<tr><td>{n}</td><td>{fr(a)}</td><td><b>{fr(b)}</b></td></tr>" for n, a, b in lignes)
197
         + "</table><br>")
198
    for nom, v in [("LBP + SVM", 47.26), ("Modèle enrichi", 90.76)]:
199
        html(f'<div>{nom} · {fr(v)}</div><div class="barre"><i style="width:{v}%"></i></div>')
200

201
# ---------------- Onglet 3 : méthodologie ----------------
202
with methodo, st.container(key="bloc_methodo"):
203
    st.markdown("""
204
**Prétraitement :** redimensionnement à 128 × 128 pixels, conversion en niveaux de gris pour le LBP.
205

206
**Modèle principal :** LBP (P = 8, R = 1, *uniform*), histogramme de 10 valeurs, StandardScaler, SVM RBF (C = 10).
207

208
**Modèle enrichi :** LBP à deux échelles sur une grille 4 × 4, couleur HSV et LAB, HOG, PCA (300), SVM RBF.
209

210
**Évaluation :** séparation stratifiée 80 % / 20 %, `random_state = 42`.
211

212
**Limites :** images prises sur fond noir dans des conditions contrôlées ; les résultats sur des photos de terrain seraient probablement plus faibles.
213
""")
214

215
html('<div class="pied">PhytoVision · Classification des maladies des plantes par LBP et SVM</div>')
216
