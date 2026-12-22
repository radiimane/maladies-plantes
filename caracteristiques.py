import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog

def _hist_lbp(lbp, n):
    h = np.bincount(lbp.astype(int).ravel(), minlength=n).astype(np.float32)
    return h / h.sum()

def _zones(a, g=4):
    return [z for ligne in np.array_split(a, g, axis=0) for z in np.array_split(ligne, g, axis=1)]

def extraire_v2(image_bgr):
    img = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = []
    # 1) LBP à deux échelles, par zones 4x4
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gris, P, R, "uniform")
        f += [_hist_lbp(z, P + 2) for z in _zones(lbp)]
    # 2) Histogramme couleur HSV 3D, fond noir ignoré
    masque = (gris > 10).astype(np.uint8)
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1, 2], masque,
                     [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    f.append(np.sqrt(h / max(h.sum(), 1)))
    # 3) Couleur moyenne et variation par zone (espace LAB)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) / 255
    for z, m in zip(_zones(lab), _zones(masque)):
        pixels = z[m > 0]
        f.append(np.concatenate([pixels.mean(0), pixels.std(0)]) if len(pixels) else np.zeros(6))
    # 4) HOG : forme des nervures, bords et taches
    f.append(hog(gris, orientations=9, pixels_per_cell=(16, 16),
                 cells_per_block=(2, 2), feature_vector=True))
    return np.concatenate(f).astype(np.float32)
