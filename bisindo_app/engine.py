"""Mesin prediksi: melatih KNN dari landmarks.csv dan memprediksi satu vektor 128 fitur."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from features import CLASSES, FEATURE_COLUMNS, ONE_HAND_CLASSES

CSV = Path(__file__).with_name("landmarks.csv")


def build(name):
    """Parameter terbaik dari GridSearchCV 5-fold (lihat notebook)."""
    if name == "KNN":
        est = KNeighborsClassifier(n_neighbors=1, metric="manhattan")
    elif name == "SVM":
        est = SVC(kernel="linear", C=1, probability=True, random_state=42)
    else:
        est = RandomForestClassifier(n_estimators=300, random_state=42)
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def train_model(name="KNN"):
    """Latih Pipeline(StandardScaler + model) pada seluruh data bersih."""
    df = pd.read_csv(CSV)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=str)
    model = build(name)
    model.fit(X, y)
    return model, X, y


def predict(model, feat):
    """Kembalikan huruf, skor teratas, dan skor per huruf.
    KNN: skor = jarak terdekat per huruf (kecil = mirip). SVM/RF: skor = probabilitas (besar = yakin)."""
    x = model.named_steps["scaler"].transform(feat.reshape(1, -1))
    clf = model.named_steps["clf"]
    if isinstance(clf, KNeighborsClassifier):
        d_all = np.abs(clf._fit_X - x).sum(axis=1)  # jarak Manhattan
        y = np.asarray(clf.classes_)[clf._y]
        sc = {c: float(d_all[y == c].min()) for c in CLASSES if (y == c).any()}
        label = min(sc, key=sc.get)
        return label, sc[label], sc, "jarak"
    p = clf.predict_proba(x)[0]
    sc = {c: float(v) for c, v in zip(clf.classes_, p)}
    label = str(clf.predict(x)[0])  # huruf resmi dari predict(), bukan argmax Platt
    return label, sc[label], sc, "probabilitas"


def expected_hands(label):
    return 1 if label in ONE_HAND_CLASSES else 2
