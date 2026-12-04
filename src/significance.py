# =============================================================================
# incertidumbre de los resultados de test con bootstrap.
#
# 1. rellenar_ic(): para cada modelo de metrics.csv calcula el intervalo de
#    confianza del 95 % del macro-F1 en test y lo escribe en ic_low / ic_high.
# 2. comparar(a, b): bootstrap PAREADO entre dos modelos (mismos proyectos en
#    cada repetición). La diferencia es significativa si su intervalo del
#    95 % no contiene el 0.
#
# Lee las predicciones guardadas con eval.save_results (results/preds_*.csv),
# EJECUCIÓN (desde la raíz del repo):   python src\significance.py
# =============================================================================
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import RESULTS_DIR, SEED

N_BOOT = 1000   # número de repeticiones del bootstrap


def cargar_test(representacion, modelo, nivel, results_dir=RESULTS_DIR):
    """Predicciones de TEST de un modelo, ordenadas por id."""
    ruta = Path(results_dir) / f"preds_{representacion}_{modelo}_{nivel}.csv"
    d = pd.read_csv(ruta)
    return d[d["split"] == "test"].sort_values("id").reset_index(drop=True)


def macro_f1(y_true, y_pred, labels):
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)


def bootstrap_ic(y_true, y_pred, n_boot=N_BOOT, seed=SEED):
    """Intervalo de confianza del 95 % del macro-F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    # Clases fijas para todas las repeticiones (si no, una muestra sin
    # alguna clase pequeña calcularía la media sobre menos clases)
    labels = np.unique(np.concatenate([y_true, y_pred]))
    rng = np.random.default_rng(seed)   # azar fijo: siempre sale lo mismo
    n = len(y_true)
    valores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)     # n proyectos al azar, con repetición
        valores[b] = macro_f1(y_true[idx], y_pred[idx], labels)
    return np.percentile(valores, [2.5, 97.5])


def rellenar_ic(results_dir=RESULTS_DIR):
    """Rellena ic_low / ic_high de las filas de test de metrics.csv."""
    ruta = Path(results_dir) / "metrics.csv"
    m = pd.read_csv(ruta)
    for i, fila in m[m["split"] == "test"].iterrows():
        d = cargar_test(fila["representacion"], fila["modelo"], fila["nivel"], results_dir)
        low, high = bootstrap_ic(d["y_true"], d["y_pred"])
        m.loc[i, "ic_low"] = round(low, 4)
        m.loc[i, "ic_high"] = round(high, 4)
        print(f"{fila['representacion']:>10} {fila['modelo']:>11} nivel {fila['nivel']}: "
              f"macro-F1 = {fila['macro_f1']:.4f}  IC95 = [{low:.4f}, {high:.4f}]")
    m.to_csv(ruta, index=False)
    return m


def comparar(a, b, results_dir=RESULTS_DIR, n_boot=N_BOOT, seed=SEED):
    """Bootstrap pareado entre dos modelos.
    a, b: tuplas (representacion, modelo, nivel), p. ej. ("tfidf", "logreg", 2)."""
    da = cargar_test(*a, results_dir=results_dir)
    db = cargar_test(*b, results_dir=results_dir)
    if not (da["id"].to_numpy() == db["id"].to_numpy()).all():
        raise ValueError("Los dos modelos no tienen los mismos proyectos de test")

    y = da["y_true"].to_numpy()
    pa, pb = da["y_pred"].to_numpy(), db["y_pred"].to_numpy()
    labels = np.unique(np.concatenate([y, pa, pb]))

    observada = macro_f1(y, pa, labels) - macro_f1(y, pb, labels)
    rng = np.random.default_rng(seed)
    n = len(y)
    dif = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)     # los MISMOS proyectos para los dos modelos
        dif[k] = macro_f1(y[idx], pa[idx], labels) - macro_f1(y[idx], pb[idx], labels)
    low, high = np.percentile(dif, [2.5, 97.5])
    significativa = not (low <= 0 <= high)
    print(f"{a} - {b}: diferencia = {observada:+.4f}  IC95 = [{low:+.4f}, {high:+.4f}]  "
          f"{'SIGNIFICATIVA' if significativa else 'no significativa'}")
    return {"diferencia": observada, "ic_low": low, "ic_high": high,
            "significativa": significativa}


if __name__ == "__main__":
    rellenar_ic()
    print()
    comparar(("tfidf", "logreg", 2), ("metadatos", "logreg", 2))
    comparar(("tfidf", "logreg", 2), ("baseline", "mayoritaria", 2))