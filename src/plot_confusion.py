"""
plot_confusion.py - Matriz de confusión sobre TEST, sin reentrenar nada.

Lee las predicciones que guardó save_results (results/preds_<rep>_<modelo>_<nivel>.csv),
se queda con las filas split == "test" y dibuja la matriz de confusión.

Por defecto usa el MLP sobre Word2Vec. Para otra variante:
    --rep meta --modelo mlp          (solo metadatos)
    --rep w2v_meta --modelo mlp      (texto + metadatos)

Nombres de las clases: se leen de data/SciVocCodes.xlsx (ruta SCIVOC_XLSX en config.py). El script
detecta solo qué columna tiene el código y cuál el nombre, y lo indica por pantalla. Si la
detección no fuera la correcta se fuerzan con --col-codigo y --col-nombre. Si no se pueden obtener,
se usan los códigos.

Qué se dibuja:
    - Cada fila es una clase REAL y cada columna la clase PREDICHA.
    - Cada fila se normaliza a 1 (fracción de los proyectos de esa clase): la diagonal es
      la sensibilidad (recall) de cada clase y se ve aunque haya clases muy desbalanceadas.
    - Nivel 2: las clases se ordenan por su categoría de primer nivel y se separan con líneas,
      de modo que los bloques de la diagonal son «hermanas» de la taxonomía. Las confusiones
      fuera de los bloques son entre categorías no relacionadas.

Además imprime y guarda:
    - qué fracción de los errores cae entre hermanas, frente a la esperada si el error fuese
      al azar (para que el número se pueda interpretar)
    - las confusiones más frecuentes
    - results/confusion_<rep>_<modelo>_nivel<n>_test.csv con la matriz de conteos

Salida: figures/confusion_<rep>_<modelo>_nivel<n>_test.png

Uso (desde src/):
    python plot_confusion.py --nivel 2
    python plot_confusion.py --nivel 1
    python plot_confusion.py --nivel 2 --col-codigo euroSciVocCode --col-nombre euroSciVocTitle
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no necesita pantalla
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from config import FIGURES_DIR, RESULTS_DIR, SCICODES_PATH


def _mapa_padres():
    """Diccionario {código nivel 2: código nivel 1} a partir de labels.normalizar_datos().
    Devuelve None si no se puede construir (entonces las clases se ordenan por código)."""
    try:
        from labels import normalizar_datos
        df, _ = normalizar_datos()
        if df.groupby("y2")["y1"].nunique().max() != 1:
            return None
        return df.drop_duplicates("y2").set_index("y2")["y1"].to_dict()
    except Exception as e:  # noqa: BLE001
        print(f"(No se pudo obtener la jerarquía de labels.py: {e}. "
              f"Las clases se ordenan por código.)")
        return None


def _extraer_nombre(valor):
    """Si el nombre es una ruta («/natural sciences/mathematics») se queda con el último tramo."""
    texto = str(valor).strip()
    if "/" in texto:
        partes = [t.strip() for t in texto.split("/") if t.strip()]
        if partes:
            texto = partes[-1]
    return texto


def _corto(texto, n=40):
    return texto if len(texto) <= n else texto[: n - 1].rstrip() + "…"


def _nombres_clases(clases, col_codigo=None, col_nombre=None):
    """Devuelve {código: nombre} para las clases dadas, o {} si no se puede.

    1) Si labels.normalizar_datos() ya devuelve un diccionario código -> nombre, se usa.
    2) Si no, se lee SciVocCodes.xlsx: se busca la columna cuyos valores contienen las clases
       (código) y, entre las de texto, la que más nombres distintos tenga para esas filas
       (la más específica), prefiriendo las llamadas title/label/name/path.
    """
    clases_set = {int(c) for c in clases}

    try:
        from labels import normalizar_datos
        _, extra = normalizar_datos()
        if isinstance(extra, dict) and extra and all(isinstance(v, str) for v in extra.values()):
            m = {int(k): _extraer_nombre(v) for k, v in extra.items()
                 if str(k).lstrip("-").isdigit()}
            if len(clases_set & set(m)) >= 0.8 * len(clases_set):
                print("Nombres de clases: tomados de labels.normalizar_datos()")
                return m
    except Exception:  # noqa: BLE001
        pass

    try:
        hojas = pd.read_excel(SCICODES_PATH, sheet_name=None)
    except Exception as e:  # noqa: BLE001
        print(f"(No se pudo leer {SCICODES_PATH}: {e}. Se usan los códigos.)")
        return {}

    mejor = None
    for hoja, d in hojas.items():
        candidatas = [col_codigo] if col_codigo else list(d.columns)
        for ccod in candidatas:
            if ccod not in d.columns:
                continue
            cod = pd.to_numeric(d[ccod], errors="coerce")
            cubiertos = len(clases_set & set(cod.dropna().astype(int)))
            if mejor is None or cubiertos > mejor[0]:
                mejor = (cubiertos, hoja, ccod, d, cod)
    if mejor is None or mejor[0] < 0.8 * len(clases_set):
        print(f"(En {Path(SCICODES_PATH).name} no se encontró una columna con los códigos de las "
              f"clases. Se usan los códigos; prueba con --col-codigo.)")
        return {}

    _, hoja, ccod, d, cod = mejor
    sub = d[cod.isin(clases_set)].copy()
    sub["_cod"] = cod[cod.isin(clases_set)].astype(int)
    sub = sub.drop_duplicates("_cod")

    textos = [c for c in d.columns
              if c != ccod and not pd.api.types.is_numeric_dtype(d[c])
              and not pd.api.types.is_datetime64_any_dtype(d[c])]
    if col_nombre:
        if col_nombre not in d.columns:
            print(f"(La columna '{col_nombre}' no existe en el Excel: {list(d.columns)}.)")
            return {}
        cnom = col_nombre
    else:
        pref = [c for c in textos if re.search(r"title|label|name|nombre|descr", str(c), re.I)]
        if not pref:
            pref = [c for c in textos if re.search(r"path", str(c), re.I)]
        pool = pref or textos
        if not pool:
            print("(No hay columnas de texto con nombres en el Excel. Se usan los códigos.)")
            return {}
        cnom = max(pool, key=lambda c: sub[c].nunique())

    print(f"Nombres de clases: hoja '{hoja}', código = '{ccod}', nombre = '{cnom}'")
    return {int(c): _extraer_nombre(n) for c, n in zip(sub["_cod"], sub[cnom])}


def _cargar_test(rep, modelo, nivel, results_dir):
    ruta = Path(results_dir) / f"preds_{rep}_{modelo}_{nivel}.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta antes el modelo correspondiente.")
    p = pd.read_csv(ruta)
    p = p[p["split"] == "test"]
    if p.empty:
        raise ValueError(f"{ruta.name} no tiene predicciones de test.")
    return p["y_true"].to_numpy(), p["y_pred"].to_numpy()


def plot_confusion(rep="w2v_glove300", modelo="mlp", nivel=2,
                   results_dir=RESULTS_DIR, figures_dir=FIGURES_DIR,
                   col_codigo=None, col_nombre=None):
    y_true, y_pred = _cargar_test(rep, modelo, nivel, results_dir)

    # --- orden de las clases ---
    clases = np.unique(np.concatenate([y_true, y_pred]))
    padres = _mapa_padres() if nivel == 2 else None
    if padres is not None and all(c in padres for c in clases):
        clases = np.array(sorted(clases, key=lambda c: (padres[c], c)))
        grupo = np.array([padres[c] for c in clases])
    else:
        padres, grupo = None, None
    K = len(clases)

    nombres = _nombres_clases(clases, col_codigo, col_nombre)
    largo = lambda c: nombres.get(int(c), str(c))                 # nombre completo
    con_codigo = lambda c: f"{largo(c)} ({c})" if int(c) in nombres else str(c)
    etiqueta = lambda c: _corto(largo(c))                        # para los ejes

    cm = confusion_matrix(y_true, y_pred, labels=clases)      # conteos
    soporte = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / np.maximum(soporte, 1)                      # cada fila suma 1

    macro_f1 = f1_score(y_true, y_pred, labels=clases, average="macro", zero_division=0)
    accuracy = float((y_true == y_pred).mean())

    # --- figura ---
    if K <= 10:
        fig, ax = plt.subplots(figsize=(8.5, 6.5) if nombres else (6.5, 5.7))
    else:
        fig, ax = plt.subplots(figsize=(13, 11) if nombres else (11, 9.7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    fs = 10 if K <= 10 else 7
    ax.set_xticklabels([etiqueta(c) for c in clases], rotation=90, fontsize=fs)
    ax.set_yticklabels([etiqueta(c) for c in clases], fontsize=fs)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    if K <= 10:   # pocas clases: se anota fracción y conteo en cada celda
        for i in range(K):
            for j in range(K):
                if cm[i, j] > 0:
                    color = "white" if cm_norm[i, j] > 0.5 else "black"
                    ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center",
                            va="center", fontsize=8, color=color)

    if grupo is not None:   # líneas entre bloques de hermanas
        cortes = np.where(grupo[1:] != grupo[:-1])[0] + 0.5
        for c in cortes:
            ax.axhline(c, color="red", linewidth=0.8)
            ax.axvline(c, color="red", linewidth=0.8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Fracción de la clase real (recall en la diagonal)")
    titulo = (f"Matriz de confusión en test: {rep} / {modelo}, nivel {nivel}\n"
              f"n = {len(y_true)}, macro-F1 = {macro_f1:.4f}, accuracy = {accuracy:.4f}")
    if grupo is not None:
        titulo += "\n(líneas rojas: separan categorías de primer nivel)"
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nombre = f"confusion_{rep}_{modelo}_nivel{nivel}_test"
    ruta_fig = out_dir / f"{nombre}.png"
    fig.savefig(ruta_fig, dpi=150)
    plt.close(fig)

    # --- matriz de conteos en CSV ---
    res_dir = Path(results_dir)
    pd.DataFrame(cm, index=[f"real_{c} {largo(c)}" for c in clases],
                 columns=[f"pred_{c} {largo(c)}" for c in clases]).to_csv(res_dir / f"{nombre}.csv")

    # --- resumen numérico ---
    print(f"Figura guardada en {ruta_fig}")
    print(f"Test (n = {len(y_true)}): macro-F1 {macro_f1:.4f}, accuracy {accuracy:.4f}")

    errores = int((y_true != y_pred).sum())
    if grupo is not None and errores > 0:
        mal = y_true != y_pred
        mismo_padre = np.array([padres[t] == padres[p] for t, p in zip(y_true[mal], y_pred[mal])])
        # esperado si cada error cayera en una clase equivocada elegida al azar
        n_en_grupo = {g: int((grupo == g).sum()) for g in np.unique(grupo)}
        azar = np.mean([(n_en_grupo[padres[t]] - 1) / (K - 1) for t in y_true[mal]])
        print(f"Errores entre categorías hermanas (mismo primer nivel): "
              f"{100 * mismo_padre.mean():.1f} %  "
              f"(esperado si el error fuese al azar: {100 * azar:.1f} %)")

    # confusiones más frecuentes (fuera de la diagonal)
    fuera = cm.copy()
    np.fill_diagonal(fuera, 0)
    top = np.dstack(np.unravel_index(np.argsort(fuera, axis=None)[::-1][:10], fuera.shape))[0]
    print("Confusiones más frecuentes (real -> predicha):")
    for i, j in top:
        if fuera[i, j] == 0:
            break
        extra = ""
        if grupo is not None:
            extra = "  [hermanas]" if grupo[i] == grupo[j] else ""
        print(f"  {con_codigo(clases[i])} -> {con_codigo(clases[j])}: "
              f"{fuera[i, j]} proyectos "
              f"({100 * fuera[i, j] / soporte[i, 0]:.0f} % de la clase real){extra}")
    return cm, clases


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    ap.add_argument("--rep", default="w2v_glove300")
    ap.add_argument("--modelo", default="mlp")
    ap.add_argument("--col-codigo", default=None, help="columna del Excel con el código de clase")
    ap.add_argument("--col-nombre", default=None, help="columna del Excel con el nombre de clase")
    args = ap.parse_args()
    plot_confusion(args.rep, args.modelo, args.nivel,
                   col_codigo=args.col_codigo, col_nombre=args.col_nombre)
