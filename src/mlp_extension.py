"""
mlp_extension.py - Extensión «¿Qué aporta el texto?» (parte B).

Compara tres modelos con la MISMA arquitectura (MLP de mlp_w2v.py), los mismos
splits y la misma métrica, para que la única diferencia sea la entrada:

    texto       Word2Vec (GloVe-300)              -> ya lo genera mlp_w2v.py
    metadatos   coste, contribución, duración,    -> 25 columnas de metadata.py
                nº de países, país coordinador
    combinado   Word2Vec + metadatos concatenados -> 300 + 25 = 325 columnas

Estrategia de fusión: concatenación de vectores (early fusion). Se pega la matriz
de texto (estandarizada con train) con la de metadatos (ya escalada por
construir_metadatos con train) y se entrena un único MLP.

Hiperparámetros (mismo criterio que mlp_w2v.py: solo se busca si no hay config guardada):
    - Por defecto se reutiliza la mejor configuración del MLP de texto
      (results/mlp_w2v_best_cfg.json): así los tres modelos son comparables y
      cualquier diferencia se debe a la entrada, no al ajuste.
    - Con --trials N se hace una búsqueda propia para esa variante (solo con
      validación) y se guarda en results/mlp_ext_<variante>_best_cfg.json.
      Si ese fichero ya existe se reutiliza; --rebuscar obliga a repetir la búsqueda.

Salidas (results/):
    metrics.csv y preds_<representacion>_mlp_<nivel>.csv   (formato común, vía save_results)
        representacion: "meta" (solo metadatos) y "w2v_meta" (combinado)
    mlp_ext_<variante>_history_nivel<n>.json               (curvas de aprendizaje)
    extension_f1_por_clase_nivel<n>_<split>.csv            (comparación por clase)

Como en mlp_w2v.py, al final de cada ejecución se evalúa UNA vez en test con el modelo
elegido con validación (el test nunca interviene en ninguna decisión). Con --sin-test
se omite, útil mientras se prueban cosas.

Uso (desde src/):
    python mlp_extension.py --nivel 2                    # metadatos y combinado (val + test)
    python mlp_extension.py --nivel 2 --trials 20        # con búsqueda propia (si no existe ya)
    python mlp_extension.py --nivel 2 --trials 20 --rebuscar
    python mlp_extension.py --nivel 1                    # nivel 1 con la misma config
    python mlp_extension.py --nivel 2 --sin-test         # sin tocar test
    python mlp_extension.py --comparar --nivel 2         # solo la tabla por clase
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from mlp_w2v import (_cfg_from_row, encode_labels, fit, predict_proba,
                     random_search, refine_top_k)

# nombre de variante -> (representacion, modelo) tal y como se guarda en results/
VARIANTES = {
    "texto": ("w2v_glove300", "mlp"),
    "metadatos": ("meta", "mlp"),
    "combinado": ("w2v_meta", "mlp"),
}
ENTRENABLES = ("metadatos", "combinado")   # "texto" ya lo hace mlp_w2v.py


# ---------------------------------------------------------------------------
# Construcción de la entrada de cada variante
# ---------------------------------------------------------------------------
def construir_X(variante, X_txt, X_meta, train_idx):
    """Devuelve la matriz de entrada (una fila por proyecto, mismo orden que df).

    El texto se estandariza con un scaler ajustado SOLO con train. Los metadatos
    ya vienen escalados de construir_metadatos (también solo con train).
    """
    from sklearn.preprocessing import StandardScaler

    if variante == "metadatos":
        return X_meta
    scaler = StandardScaler().fit(X_txt[train_idx])
    X_t = scaler.transform(X_txt)
    if variante == "texto":
        return X_t
    return np.hstack([X_t, X_meta])


def _cargar_cfg(variante, out_dir):
    """Config de la variante si se buscó una propia; si no, la del MLP de texto."""
    for nombre in (f"mlp_ext_{variante}_best_cfg.json", "mlp_w2v_best_cfg.json"):
        ruta = out_dir / nombre
        if ruta.exists():
            with open(ruta, encoding="utf-8") as f:
                cfg = _cfg_from_row(json.load(f))
            print(f"[{variante}] configuración tomada de {nombre}: {cfg}")
            return cfg
    raise FileNotFoundError(
        "No hay configuración guardada. Ejecuta antes: python mlp_w2v.py --nivel 2")


# ---------------------------------------------------------------------------
# Entrenamiento de una variante
# ---------------------------------------------------------------------------
def run_variante(variante, nivel=2, n_trials=0, refine=True,
                 evaluar_test=True, rebuscar=False, results_dir=None):
    """Entrena una variante con train, elige/usa la config con val y guarda resultados.
    Con evaluar_test=True evalúa además UNA vez en test con el modelo ya elegido."""
    from config import SEED, SPLITS_PATH, RESULTS_DIR
    from eval import save_results
    from labels import normalizar_datos
    from metadata import construir_metadatos
    from w2v_features import load_or_build

    if variante not in ENTRENABLES:
        raise ValueError(f"variante debe ser una de {ENTRENABLES}")
    out_dir = Path(results_dir) if results_dir is not None else Path(RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, _ = normalizar_datos()
    s = np.load(SPLITS_PATH)
    assert (df["projectID"].to_numpy() == s["project_ids"]).all(), \
        "df y splits.npz no están alineados"
    train_idx, val_idx, test_idx = s["train_idx"], s["val_idx"], s["test_idx"]

    X_txt, _, _, _ = load_or_build(df)
    # .to_numpy(): se indexa siempre por POSICIÓN, no por el índice de df
    X_meta = construir_metadatos(df, train_idx).to_numpy(dtype=np.float32)
    assert len(X_txt) == len(X_meta) == len(df)

    X = construir_X(variante, X_txt, X_meta, train_idx)
    print(f"[{variante}] nivel {nivel}: entrada con {X.shape[1]} columnas")

    col = "y2" if nivel == 2 else "y1"
    y_idx, classes = encode_labels(df[col].to_numpy(), df[col].to_numpy())
    n_classes = len(classes)
    y_train, y_val = y_idx[train_idx], y_idx[val_idx]
    ids = df["projectID"].to_numpy()

    # --- hiperparámetros ---
    cfg_path = out_dir / f"mlp_ext_{variante}_best_cfg.json"
    buscar = nivel == 2 and n_trials > 0 and (rebuscar or not cfg_path.exists())
    if nivel == 2 and n_trials > 0 and not buscar:
        print(f"[{variante}] ya existe {cfg_path.name}: se reutiliza (usa --rebuscar para repetir)")
    if buscar:
        search = random_search(X[train_idx], y_train, X[val_idx], y_val, n_classes,
                               n_trials=n_trials, seed=SEED)
        search.to_csv(out_dir / f"mlp_ext_{variante}_search_nivel2.csv", index=False)
        if refine:
            ref = refine_top_k(search, X[train_idx], y_train, X[val_idx], y_val,
                               n_classes, top_k=3, seeds=(SEED, SEED + 1, SEED + 2))
            ref.to_csv(out_dir / f"mlp_ext_{variante}_refine_nivel2.csv", index=False)
            cfg = _cfg_from_row(ref.iloc[0])
        else:
            cfg = _cfg_from_row(search.iloc[0])
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({**cfg, "hidden": list(cfg["hidden"])}, f, indent=2)
        print(f"[{variante}] mejor configuración propia: {cfg}")
    else:
        cfg = _cargar_cfg(variante, out_dir)

    # --- entrenamiento final (pesos de la mejor época según val) ---
    model, history, best_epoch = fit(X[train_idx], y_train, X[val_idx], y_val, n_classes,
                                     seed=SEED, verbose=False, **cfg)
    representacion, modelo = VARIANTES[variante]

    pred_val = predict_proba(model, X[val_idx]).argmax(axis=1)
    res = save_results(representacion, modelo, nivel, "val", ids[val_idx],
                       classes[y_val], classes[pred_val], results_dir=out_dir)
    print(f"[{variante}] nivel {nivel} (val): macro-F1 {res['macro_f1']:.4f}, "
          f"accuracy {res['accuracy']:.4f}, mejor época {best_epoch}")

    with open(out_dir / f"mlp_ext_{variante}_history_nivel{nivel}.json", "w",
              encoding="utf-8") as f:
        json.dump({**history, "best_epoch": best_epoch,
                   "cfg": {**cfg, "hidden": list(cfg["hidden"])}}, f)

    # --- evaluación final en test (una vez, con el modelo elegido con val) ---
    if evaluar_test:
        y_test = y_idx[test_idx]
        pred_test = predict_proba(model, X[test_idx]).argmax(axis=1)
        res_t = save_results(representacion, modelo, nivel, "test", ids[test_idx],
                             classes[y_test], classes[pred_test], results_dir=out_dir)
        print(f"[{variante}] nivel {nivel} (TEST): macro-F1 {res_t['macro_f1']:.4f}, "
              f"accuracy {res_t['accuracy']:.4f}")
    return model, history, cfg


# ---------------------------------------------------------------------------
# Comparación texto vs. metadatos vs. combinado (por clase)
# ---------------------------------------------------------------------------
def comparar(nivel=2, split="val", results_dir=None):
    """Tabla de F1 por clase de las tres variantes, a partir de los CSV de predicciones.

    Responde a: ¿cuánto de lo que consigue el texto se obtiene sin los resúmenes?
    Devuelve el DataFrame (una fila por clase) y lo guarda en results/.
    """
    from config import RESULTS_DIR

    out_dir = Path(results_dir) if results_dir is not None else Path(RESULTS_DIR)

    preds = {}
    for variante, (rep, mod) in VARIANTES.items():
        ruta = out_dir / f"preds_{rep}_{mod}_{nivel}.csv"
        if not ruta.exists():
            print(f"Falta {ruta.name}: se omite la variante '{variante}'")
            continue
        p = pd.read_csv(ruta)
        p = p[p["split"] == split].set_index("id")
        if p.empty:
            print(f"'{variante}' no tiene predicciones de {split}: se omite")
            continue
        preds[variante] = p
    if len(preds) < 2:
        print("Se necesitan al menos dos variantes para comparar.")
        return None

    # mismos proyectos y mismo orden en todas las variantes
    ids_comunes = None
    for p in preds.values():
        ids_comunes = p.index if ids_comunes is None else ids_comunes.intersection(p.index)
    preds = {k: p.loc[ids_comunes].sort_index() for k, p in preds.items()}
    ref = next(iter(preds.values()))
    for k, p in preds.items():
        assert (p["y_true"].to_numpy() == ref["y_true"].to_numpy()).all(), \
            f"y_true de '{k}' no coincide con el de las demás variantes"

    y_true = ref["y_true"].to_numpy()
    clases = np.unique(y_true)
    tabla = pd.DataFrame({"clase": clases})
    tabla["soporte"] = [int((y_true == c).sum()) for c in clases]

    resumen = {}
    for variante, p in preds.items():
        y_pred = p["y_pred"].to_numpy()
        tabla[f"f1_{variante}"] = f1_score(y_true, y_pred, labels=clases,
                                           average=None, zero_division=0)
        resumen[variante] = f1_score(y_true, y_pred, labels=clases,
                                     average="macro", zero_division=0)
    if "texto" in preds and "combinado" in preds:
        tabla["delta_combinado_texto"] = tabla["f1_combinado"] - tabla["f1_texto"]

    ruta_out = out_dir / f"extension_f1_por_clase_nivel{nivel}_{split}.csv"
    tabla.to_csv(ruta_out, index=False)

    print(f"\nmacro-F1 ({split}, nivel {nivel}, n = {len(y_true)}):")
    for v, m in resumen.items():
        print(f"  {v:<10} {m:.4f}")
    if "texto" in resumen and "metadatos" in resumen and resumen["texto"] > 0:
        print(f"  metadatos alcanza el {100 * resumen['metadatos'] / resumen['texto']:.0f} % "
              f"del macro-F1 del texto")
    print("Las diferencias pequeñas pueden caer dentro de la incertidumbre del test: "
          "valorarlas con el bootstrap antes de concluir.")
    print(f"Tabla por clase guardada en {ruta_out}")
    return tabla


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    ap.add_argument("--variante", choices=ENTRENABLES + ("ambas",), default="ambas")
    ap.add_argument("--trials", type=int, default=0,
                    help="0 = reutiliza la config del MLP de texto; >0 = búsqueda propia (nivel 2)")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--sin-test", action="store_true",
                    help="no evalúa en test (por defecto sí, una vez, al final)")
    ap.add_argument("--rebuscar", action="store_true",
                    help="repite la búsqueda aunque ya exista la configuración guardada")
    ap.add_argument("--comparar", action="store_true",
                    help="solo genera la tabla por clase con lo ya guardado")
    args = ap.parse_args()

    if not args.comparar:
        variantes = ENTRENABLES if args.variante == "ambas" else (args.variante,)
        for v in variantes:
            run_variante(v, nivel=args.nivel, n_trials=args.trials,
                         refine=not args.no_refine, evaluar_test=not args.sin_test,
                         rebuscar=args.rebuscar)
    comparar(nivel=args.nivel, split="val")
    if not args.sin_test:
        comparar(nivel=args.nivel, split="test")
"""Salida:

[metadatos] nivel 2: entrada con 25 columnas
[metadatos] configuración tomada de mlp_w2v_best_cfg.json: {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 128}
[metadatos] nivel 2 (val): macro-F1 0.0387, accuracy 0.0684, mejor época 16
[metadatos] nivel 2 (TEST): macro-F1 0.0351, accuracy 0.0611
[combinado] nivel 2: entrada con 325 columnas
[combinado] configuración tomada de mlp_w2v_best_cfg.json: {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 128}
[combinado] nivel 2 (val): macro-F1 0.3353, accuracy 0.4311, mejor época 99
[combinado] nivel 2 (TEST): macro-F1 0.3393, accuracy 0.4410

macro-F1 (val, nivel 2, n = 4797):
  texto      0.3241
  metadatos  0.0387
  combinado  0.3353
  metadatos alcanza el 12 % del macro-F1 del texto
Las diferencias pequeñas pueden caer dentro de la incertidumbre del test: valorarlas con el bootstrap antes de concluir.

macro-F1 (test, nivel 2, n = 4798):
  texto      0.3423
  metadatos  0.0351
  combinado  0.3393
  metadatos alcanza el 10 % del macro-F1 del texto
Las diferencias pequeñas pueden caer dentro de la incertidumbre del test: valorarlas con el bootstrap antes de concluir.
"""