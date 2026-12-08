"""
mlp_w2v.py - MLP en PyTorch sobre los vectores de documento.

Contenido:
    MLP            red totalmente conectada con ReLU y dropout
    fit            entrena con early stopping sobre el macro-F1 de validación
    predict_proba  probabilidades por clase
    random_search  búsqueda aleatoria de hiperparámetros (solo con validación)

IMPORTANTE: X_train / X_val ya deben venir estandarizados (scaler ajustado solo con train)
y las etiquetas como enteros 0..K-1 (ver encode_labels).
El conjunto de test NO se usa aquí.

Prueba rápida (desde la raíz del repo):  python src/mlp_w2v.py
"""
import copy
import random
import argparse
import ast
import numpy as np
import pandas as pd
import torch
import json
from pathlib import Path
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_labels(y_all, y_subset):
    """
    PyTorch necesita que las clases sean enteros de 0 a K-1, pero las nuestras
    son códigos como 49 o 23. Esta función construye el mapeo

    Códigos de clase (p. ej. 49, 23) -> enteros 0..K-1, con un mapeo fijo.

    El mapeo se construye con TODAS las etiquetas del df (solo es el listado de
    clases, no usa información de test), así que es el mismo en val, test y nivel.
    Devuelve (índices, classes) donde classes[i] es el código original de la clase i.
    """
    classes = np.unique(y_all)  # Selecciona las clase y las ordena [10, 23, 27, 49, ...]
    return np.searchsorted(classes, y_subset), classes  # Asigna a cada clase una posición ej: 49 -> posición 3


class MLP(nn.Module):
    # Clase que hereda de nn.Module
    def __init__(self, in_dim, n_classes, hidden=(512, 256), dropout=0.3):
        """
        in_dim = número de entradas (300 con GloVe)
        n_classes = número de neuronas de salida (39 si es para el nivel 2 o 6 si es para el nivel 1)
        hidden = Tamaño de las capas ocultas en una tupla (capas de 512 y 256 neuronas inicialmente)
        dropout = Probabilidad de apagar cada neurona del entrenamiento (se usa por el sobreajuste)
        """
        super().__init__() # Llama al constructor de nn.Module
        layers = [] # Lista de capas
        prev = in_dim   # Guarda cuántas salidas tiene la última capa añadida, que es el número de entradas de la siguiente.
        """
        El bucle siguiente se ejecuta una vez por cada tamaño de hidden
        En cada vuelta se añaden 3 bloques a ls lista "layers"
        1) La capa con pesos , recibe prev (nº de entradas) y devuelve h (nº de salidas=neuronas de la capa).
        Es donde está lo que se aprende.
        2) El activador que pone a 0 los valores negativos.
        3) El Dropout que apaga de forma aleatoria el 30% de las neuronas.
        La última capa no necesita activador (puede devolver números negativos) y devuelve tantas salidas como 
        clases de proyectos haya (39 para nivel 2 o 6 para el nivel 1)
        """
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))   # logits; la softmax va en la pérdida (no necesita activador, no se apagan neuronas)
        """
        nn.Sequential es un contenedor que ejecuta las capas una detrás de otra, en el orden de la lista.
        El * desempaqueta la lista: convierte [a, b, c] en los argumentos separados a, b, c, que es lo que espera Sequential
        Se guarda como self.net para que forme parte de la clase y PyTorch lo reconozca
        """
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        Dice como usar la red, ej: cuando se escribe model(xb) , PyTorch llama a forward, que pasa el lote xb por toda la
        secuencia. Nunca se llama directamente a forward, sino al propio modelo (model(xb)), para que PyTorch pueda hacer sus
        tareas internas, como el seguimiento de gradientes 
        """
        return self.net(x)


def _make_loader(X, y, batch_size, shuffle):
    """Empareja cada fila de X con su etiqueta y construye un iterador que entrega los datos por lotes.
    shuffle=True baraja el orden en cada época, para que los lotes no sean siempre iguales"""
    dataset = TensorDataset(
        torch.as_tensor(X, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _evaluate_val(model, X_val, y_val, criterion, device, n_classes):
    model.eval()    # Se pone el modo eval (ya no se apagan el 30% de las neuronas)
    with torch.no_grad():
        # convierte arrays de NumPy en tensores de PyTorch, y a la vez los coloca en el dispositivo
        xb = torch.as_tensor(X_val, dtype=torch.float32, device=device)
        yb = torch.as_tensor(y_val, dtype=torch.long, device=device)
       
        logits = model(xb)  # Llamada con todos los proyectos de validación a la vez
        loss = criterion(logits, yb).item() # Compara las puntuaciones con las etiquetas reales y devuelve un único número.
        """
        .argmax(dim=1)	Para cada fila, devuelve la posición del mayor valor
        .cpu()	Trae el resultado de la GPU a la CPU (si ya está en la CPU, no cambia nada)
        .numpy()	Lo convierte en un array de NumPy
        """
        pred = logits.argmax(dim=1).cpu().numpy()
    macro_f1 = f1_score(y_val, pred, labels=np.arange(n_classes),
                        average="macro", zero_division=0)
    return loss, macro_f1


def fit(X_train, y_train, X_val, y_val, n_classes,
        hidden=(512, 256), dropout=0.3, lr=1e-3, weight_decay=1e-4,
        batch_size=256, max_epochs=100, patience=10,
        use_class_weights=True, seed=42, device="cpu", verbose=True):
    """Entrena el MLP. Devuelve (modelo con los mejores pesos, historial, mejor época)."""
    set_seed(seed)
    """Se selecciona un dispositivo para trabajar (normalmente CPU) aunque si el dispositivo detecta una GPU de NVIDIA (cuda)
        puede mover los datos ahí para trabajar. Lo pongo por defecto en cpu aunque pude ser útil cambiarlo si se trabaja en 
        Google Collab.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    """Crea la red y mueve los datos al dispositivo en el que vaya a trabajar si es cuda si no se dejan donde están"""
    model = MLP(X_train.shape[1], n_classes, hidden, dropout).to(device)    # crea la red; device = "cpu" o "cuda"

    """"
    Este bloque calcula un peso por clase, que hace que equivocarse en una clase pequeña cuente más en la pérdida 
    que equivocarse en una grande. Sirve para compensar el desbalance.
    """
    if use_class_weights:
        # peso de cada clase inversamente proporcional a su frecuencia en train
        counts = np.bincount(y_train, minlength=n_classes)  # Cuenta cuantas veces aparece un número entero
        pesos = len(y_train) / (n_classes * np.maximum(counts, 1))  # Cuanto más rara es la clase, mayor es su peso
        weight = torch.as_tensor(pesos, dtype=torch.float32, device=device) # Convierte el array de NumPy en un tensor de PyTorch
    else:
        weight = None

    criterion = nn.CrossEntropyLoss(weight=weight)  # pérdida, con pesos de clase
    # lr = learning rate
    """
    El optimizador AdamW usa el descenso por gradiente para actualizar los pesos de la red usando memoria y adaptando
    el paso a cada peso. El optimizador no hace nada por sí solo. Actúa cuando el bucle lo llama
    optimizer.zero_grad()    # borra los gradientes del lote anterior
    loss.backward()          # calcula los gradientes de cada peso
    optimizer.step()         # AQUÍ el optimizador mueve los pesos
    Sin step(), los gradientes se calculan pero la red no aprende nada
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) # Esto se encarga de actualizar los pesos de la red, usando los gradientes que ya calculó la retropropagación.
    """La red no recibe los 22.000 proyectos (train) de golpe ni uno a uno: Lotes de 256 -> Compromiso: pasos frecuentes,
    razonablemente estables y rápidos de calcular"""
    loader = _make_loader(X_train, y_train, batch_size, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    sin_mejora = 0

    for epoch in range(1, max_epochs + 1):
        model.train()   # pone la red en modo entrenamiento (apaga al azar el 30 % de las neuronas en cada paso.).
        total = 0.0
        for xb, yb in loader:   # para cada lote
            xb = xb.to(device)  # copia el tensor al dispositivo
            yb = yb.to(device)  # copia el tensor al dispositivo
            optimizer.zero_grad()   # 1. borra los gradientes del paso anterior
            loss = criterion(model(xb), yb) # 2. predice y mide el error
            loss.backward()      # 3. calcula los gradientes (retropropagación)
            optimizer.step()     # 4. actualiza los pesos
            total += loss.item() * len(xb)
        train_loss = total / len(y_train)
        # Evalúa la red sobre el conjunto de validación
        val_loss, val_f1 = _evaluate_val(model, X_val, y_val, criterion, device, n_classes) 
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)

        if verbose:
            print(f"época {epoch:3d}  train_loss {train_loss:.4f}  "
                  f"val_loss {val_loss:.4f}  val_macro_f1 {val_f1:.4f}")

        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())  # guarda una copia de los pesos
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= patience:
                if verbose:
                    print(f"Early stopping en la época {epoch} (mejor: {best_epoch})")
                break

    model.load_state_dict(best_state)   # recupera los mejores pesos
    return model, history, best_epoch


def predict_proba(model, X, device=None, batch_size=2048):
    """Probabilidades (n, K). La predicción es proba.argmax(axis=1).
    Pasa los datos por la red en trozos de 2.048 (para no saturar la memoria) y aplica softmax a los logits.
    Devuelve una matriz (n, K) de probabilidades. La predicción es .argmax(axis=1)"""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    salidas = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
            salidas.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(salidas)

# ---------------------------------------------------------------------------
# Selección de hiperparámetros
# ---------------------------------------------------------------------------
# Espacio de búsqueda: 4 * 3 * 3 * 3 * 3 = 324 combinaciones.
SEARCH_SPACE = {
    "hidden": [(256,), (512,), (512, 256), (1024, 512)],  # capacidad de la red
    "dropout": [0.1, 0.3, 0.5],                           # regularización
    "lr": [1e-3, 3e-4, 1e-4],                             # tamaño del paso
    "weight_decay": [0.0, 1e-4, 1e-2],                    # penalización de pesos grandes
    "batch_size": [128, 256, 512],                        # ejemplos por paso
}
# hidden: Número y tamaño de las capas: más capacidad cuanto mayor
# dropout: Fracción de neuronas apagadas: más regularización cuanto mayor
# lr: Tamaño del paso
# weight_decay: Penalización a los pesos grandes
# batch_size: Ejemplos por paso
HP_NAMES = list(SEARCH_SPACE)


def _cfg_from_row(row):
    """Convierte una fila del DataFrame de búsqueda en un dict de argumentos para fit()
    (con tipos de Python; si 'hidden' vino de un CSV es un texto y se vuelve a tupla)."""
    hidden = row["hidden"]
    if isinstance(hidden, str):
        hidden = ast.literal_eval(hidden)
    return {
        "hidden": tuple(hidden),
        "dropout": float(row["dropout"]),
        "lr": float(row["lr"]),
        "weight_decay": float(row["weight_decay"]),
        "batch_size": int(row["batch_size"]),
    }


def random_search(X_train, y_train, X_val, y_val, n_classes, n_trials=20, seed=42,
                  space=None, **fit_kwargs):
    """Búsqueda aleatoria. Elige SOLO con validación. Devuelve un DataFrame ordenado.

    Cada intento sortea una combinación (sin repetir), entrena una red completa con
    fit (con early stopping) y anota su mejor macro-F1 de validación.
    fit_kwargs se pasa a fit (p. ej. max_epochs=5 para una prueba rápida).
    """
    space = space or SEARCH_SPACE
    rng = random.Random(seed)
    n_total = int(np.prod([len(v) for v in space.values()]))
    n_trials = min(n_trials, n_total)

    vistos = set()
    filas = []
    while len(filas) < n_trials:
        cfg = {nombre: rng.choice(opciones) for nombre, opciones in space.items()}
        clave = tuple(str(cfg[k]) for k in space)
        if clave in vistos:
            continue
        vistos.add(clave)

        _, history, best_epoch = fit(X_train, y_train, X_val, y_val, n_classes,
                                     seed=seed, verbose=False, **cfg, **fit_kwargs)
        fila = dict(cfg)
        fila["best_epoch"] = best_epoch
        fila["val_macro_f1"] = max(history["val_macro_f1"])
        filas.append(fila)
        print(f"[{len(filas)}/{n_trials}] {fila}")
    return pd.DataFrame(filas).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)


def refine_top_k(search_df, X_train, y_train, X_val, y_val, n_classes,
                 top_k=3, seeds=(0, 1, 2), **fit_kwargs):
    """Re-entrena las top_k mejores configuraciones con varias semillas y devuelve una
    tabla con la media y la desviación del macro-F1 de validación.

    Motivo: con una sola semilla, la diferencia entre las mejores configuraciones puede
    ser ruido de inicialización. Elegir por la media de varias semillas es más robusto.
    """
    filas = []
    for i in range(min(top_k, len(search_df))):
        cfg = _cfg_from_row(search_df.iloc[i])
        scores = []
        for sd in seeds:
            _, history, _ = fit(X_train, y_train, X_val, y_val, n_classes,
                                seed=sd, verbose=False, **cfg, **fit_kwargs)
            scores.append(max(history["val_macro_f1"]))
        fila = dict(cfg)
        fila["val_f1_mean"] = float(np.mean(scores))
        fila["val_f1_std"] = float(np.std(scores))
        filas.append(fila)
        print(f"[refino {i + 1}/{top_k}] {cfg}  F1 = {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    return pd.DataFrame(filas).sort_values("val_f1_mean", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pipeline completo (solo usa train y val)
# ---------------------------------------------------------------------------
REPRESENTACION = "w2v_glove300"
MODELO = "mlp"


def run(nivel=2, n_trials=20, refine=True):
    """Nivel 2: busca hiperparámetros, elige la mejor config y la guarda en JSON.
    Nivel 1: reutiliza esa config (el plan pide repetir la mejor configuración).
    En ambos casos reentrena con la config elegida y guarda predicciones y métricas de VAL.
    Al final se evalúa una sola vez en test."""
    from sklearn.preprocessing import StandardScaler
    from config import SPLITS_PATH, SEED, RESULTS_DIR
    from labels import normalizar_datos
    from w2v_features import load_or_build
    from eval import save_results

    out_dir = Path(RESULTS_DIR)
    
    df, _ = normalizar_datos()
    X, _, _, _ = load_or_build(df)

    s = np.load(SPLITS_PATH)
    # Compara los ids de df y splits.npz para ver que sean idénticos y están en el mismo orden y si no termina el programa
    assert (df["projectID"].to_numpy() == s["project_ids"]).all()
    train_idx, val_idx = s["train_idx"], s["val_idx"]

    col = "y2" if nivel == 2 else "y1"
    y_idx, classes = encode_labels(df[col].to_numpy(), df[col].to_numpy())

    """
    y_idx contiene las 31982 etiquetas (una por proyecto) numeradas de 0 a 38
    classes contiene las 39 etiquetas (si es nivel 2) reales ordenadas --> [ 33  35  37  39  41  43  45  47  49  51  53  57  59  61  63  65  67  69
                                                            71  73  75  77  79  81  83  87  89  91  93  97  99 101 103 105 107 109
                                                            111 113 115]
    """
    
    """
    A continuación se estandariza, las 300 dimensiones de GloVe tienen escalas distintas, y las redes neuronales
    y la regresión regularizada se entrenan peor con entradas de magnitudes muy diferentes.
    Sin estandarizar, las dimensiones con valores grandes dominan las actualizaciones de los pesos.
    La media y la desviación son parámetros estimados a partir de los datos. Si los calcularamos con todos los proyectos,
    usaríamos información de validación y de test para decidir cómo se transforma el entrenamiento, por eso se calcula sobre train.
    """

    n_classes = len(classes)

    scaler = StandardScaler().fit(X[train_idx])          # SOLO train
    X_train = scaler.transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])
    y_train, y_val = y_idx[train_idx], y_idx[val_idx]

    best_cfg_path = out_dir / "mlp_w2v_best_cfg.json"

    if nivel == 2 and not best_cfg_path.exists():
        # 1) búsqueda aleatoria (una semilla)
        search = random_search(X_train, y_train, X_val, y_val, n_classes,
                               n_trials=n_trials, seed=SEED)
        search.to_csv(out_dir / "mlp_w2v_search_nivel2.csv", index=False)

        # 2) refino de las mejores con varias semillas
        if refine:
            refined = refine_top_k(search, X_train, y_train, X_val, y_val, n_classes,
                                   top_k=3, seeds=(SEED, SEED + 1, SEED + 2))
            refined.to_csv(out_dir / "mlp_w2v_refine_nivel2.csv", index=False)
            best_cfg = _cfg_from_row(refined.iloc[0])
        else:
            best_cfg = _cfg_from_row(search.iloc[0])

        with open(best_cfg_path, "w", encoding="utf-8") as f:
            json.dump(best_cfg, f, indent=2)
        print("Mejor configuración (nivel 2):", best_cfg)
    else:
        if not best_cfg_path.exists():
            raise FileNotFoundError("Primero ejecuta el nivel 2 (python src/mlp_w2v.py --nivel 2)")
        with open(best_cfg_path, encoding="utf-8") as f:
            best_cfg = _cfg_from_row(json.load(f))
        print("Configuración reutilizada del nivel 2:", best_cfg)

    # 3) reentrenamiento final con la config elegida (pesos de la mejor época)
    model, history, best_epoch = fit(X_train, y_train, X_val, y_val, n_classes,
                                     seed=SEED, verbose=False, **best_cfg)
    pred = predict_proba(model, X_val).argmax(axis=1)

    # 4) guardar resultados de VALIDACIÓN (formato común) e historial para las curvas
    res = save_results(REPRESENTACION, MODELO, nivel, "val",
                       df["projectID"].to_numpy()[val_idx],
                       classes[y_val], classes[pred], results_dir=out_dir)

    # 5) evaluacion final en test (una vez, con el modelo elegido)
    test_idx = s["test_idx"]
    X_test = scaler.transform(X[test_idx])     # mismo scaler, ajustado solo con train
    pred_test = predict_proba(model, X_test).argmax(axis=1)
    res_test = save_results(REPRESENTACION, MODELO, nivel, "test",
                            df["projectID"].to_numpy()[test_idx],
                            classes[y_idx[test_idx]], classes[pred_test],
                            results_dir=out_dir)
    print(f"MLP nivel {nivel} (test): macro-F1 {res_test['macro_f1']:.4f}, "
          f"accuracy {res_test['accuracy']:.4f}")

    with open(out_dir / f"mlp_w2v_history_nivel{nivel}.json", "w", encoding="utf-8") as f:
        json.dump({**history, "best_epoch": best_epoch, "cfg": {**best_cfg, "hidden": list(best_cfg["hidden"])}}, f)

    print(f"MLP nivel {nivel} (val): macro-F1 {res['macro_f1']:.4f}, "
          f"accuracy {res['accuracy']:.4f}, mejor época {best_epoch}")
    return model, history, best_cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--no-refine", action="store_true", help="salta el refino con varias semillas")
    args = ap.parse_args()
    run(nivel=args.nivel, n_trials=args.trials, refine=not args.no_refine)

    """Salida nivel 2:
[1/20] {'hidden': (256,), 'dropout': 0.1, 'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 128, 'best_epoch': 34, 'val_macro_f1': 0.3051437808735301}
[2/20] {'hidden': (512,), 'dropout': 0.1, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 512, 'best_epoch': 90, 'val_macro_f1': 0.31550684830794856}
[3/20] {'hidden': (256,), 'dropout': 0.5, 'lr': 0.0003, 'weight_decay': 0.0, 'batch_size': 128, 'best_epoch': 55, 'val_macro_f1': 0.3224432334531134}
[4/20] {'hidden': (256,), 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 0.01, 'batch_size': 512, 'best_epoch': 37, 'val_macro_f1': 0.31569169854533957}
[5/20] {'hidden': (256,), 'dropout': 0.5, 'lr': 0.001, 'weight_decay': 0.01, 'batch_size': 512, 'best_epoch': 55, 'val_macro_f1': 0.322344117482858}
[6/20] {'hidden': (1024, 512), 'dropout': 0.1, 'lr': 0.0003, 'weight_decay': 0.01, 'batch_size': 256, 'best_epoch': 26, 'val_macro_f1': 0.32545080857540903}
[7/20] {'hidden': (256,), 'dropout': 0.1, 'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 256, 'best_epoch': 92, 'val_macro_f1': 0.31541884683846494}
[8/20] {'hidden': (512, 256), 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 0.0001, 'batch_size': 128, 'best_epoch': 19, 'val_macro_f1': 0.3098812614359949}
[9/20] {'hidden': (256,), 'dropout': 0.3, 'lr': 0.001, 'weight_decay': 0.0001, 'batch_size': 256, 'best_epoch': 27, 'val_macro_f1': 0.32105719755958606}
[10/20] {'hidden': (512, 256), 'dropout': 0.1, 'lr': 0.0001, 'weight_decay': 0.0001, 'batch_size': 512, 'best_epoch': 60, 'val_macro_f1': 0.3090876104682814}
[11/20] {'hidden': (256,), 'dropout': 0.3, 'lr': 0.001, 'weight_decay': 0.01, 'batch_size': 256, 'best_epoch': 27, 'val_macro_f1': 0.3196162486157972}
[12/20] {'hidden': (512, 256), 'dropout': 0.5, 'lr': 0.001, 'weight_decay': 0.01, 'batch_size': 128, 'best_epoch': 42, 'val_macro_f1': 0.29622336411073735}
[13/20] {'hidden': (256,), 'dropout': 0.5, 'lr': 0.001, 'weight_decay': 0.0001, 'batch_size': 128, 'best_epoch': 40, 'val_macro_f1': 0.3214360433063954}
[14/20] {'hidden': (512,), 'dropout': 0.1, 'lr': 0.0003, 'weight_decay': 0.0001, 'batch_size': 256, 'best_epoch': 32, 'val_macro_f1': 0.3279476375251417}
[15/20] {'hidden': (512, 256), 'dropout': 0.1, 'lr': 0.0003, 'weight_decay': 0.0001, 'batch_size': 128, 'best_epoch': 23, 'val_macro_f1': 0.3195131786841118}
[16/20] {'hidden': (512, 256), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.01, 'batch_size': 128, 'best_epoch': 66, 'val_macro_f1': 0.30272547357782453}
[17/20] {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 128, 'best_epoch': 83, 'val_macro_f1': 0.3241337878223538}
[18/20] {'hidden': (1024, 512), 'dropout': 0.3, 'lr': 0.0003, 'weight_decay': 0.01, 'batch_size': 512, 'best_epoch': 19, 'val_macro_f1': 0.31119715687027355}
[19/20] {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0003, 'weight_decay': 0.0, 'batch_size': 128, 'best_epoch': 31, 'val_macro_f1': 0.3224025102965285}
[20/20] {'hidden': (256,), 'dropout': 0.3, 'lr': 0.0003, 'weight_decay': 0.0001, 'batch_size': 128, 'best_epoch': 27, 'val_macro_f1': 0.31477296267015836}
[refino 1/3] {'hidden': (512,), 'dropout': 0.1, 'lr': 0.0003, 'weight_decay': 0.0001, 'batch_size': 256}  F1 = 0.3219 ± 0.0043
[refino 2/3] {'hidden': (1024, 512), 'dropout': 0.1, 'lr': 0.0003, 'weight_decay': 0.01, 'batch_size': 256}  F1 = 0.3219 ± 0.0030
[refino 3/3] {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 128}  F1 = 0.3224 ± 0.0028
Mejor configuración (nivel 2): {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 128}
MLP nivel 2 (val): macro-F1 0.3241, accuracy 0.4198, mejor época 83
    """

"""
Salida nivel 1:

Configuración reutilizada del nivel 2: {'hidden': (512,), 'dropout': 0.5, 'lr': 0.0001, 'weight_decay': 0.0, 'batch_size': 128}
MLP nivel 1 (val): macro-F1 0.5922, accuracy 0.6289, mejor época 44
"""

# if __name__ == "__main__":
#     from sklearn.preprocessing import StandardScaler
#     from config import SPLITS_PATH, SEED
#     from labels import normalizar_datos
#     from w2v_features import load_or_build
#     from eval import evaluate

#     df, _ = normalizar_datos()
#     # X, _, _, _ = load_or_build(df, model_name="word2vec-google-news-300")

#     X, _, _, _ = load_or_build(df)

#     s = np.load(SPLITS_PATH)
#     # Compara los ids de df y splits.npz para ver que sean idénticos y están en el mismo orden y si no termina el programa
#     assert (df["projectID"].to_numpy() == s["project_ids"]).all()   
#     train_idx, val_idx = s["train_idx"], s["val_idx"]

#     y_idx, classes = encode_labels(df["y2"].to_numpy(), df["y2"].to_numpy())
    
    # scaler = StandardScaler().fit(X[train_idx])          # SOLO train
    # X_train = scaler.transform(X[train_idx])
    # X_val = scaler.transform(X[val_idx])

    # model, history, best_epoch = fit(X_train, y_idx[train_idx], X_val, y_idx[val_idx],
    #                                  n_classes=len(classes), seed=SEED)
    # pred = predict_proba(model, X_val).argmax(axis=1)
    # res = evaluate(classes[y_idx[val_idx]], classes[pred])
    # print(f"MLP por defecto (val): macro-F1 {res['macro_f1']:.4f}, accuracy {res['accuracy']:.4f}, "
    #       f"mejor época {best_epoch}")



"""
Salida sin búsqueda de hiperparámetros:

época   1  train_loss 2.8761  val_loss 2.4948  val_macro_f1 0.2450
época   2  train_loss 2.3136  val_loss 2.3614  val_macro_f1 0.2522
época   3  train_loss 2.1217  val_loss 2.3659  val_macro_f1 0.2691
época   4  train_loss 1.9420  val_loss 2.3587  val_macro_f1 0.2796
época   5  train_loss 1.8322  val_loss 2.4353  val_macro_f1 0.2779
época   6  train_loss 1.7282  val_loss 2.5376  val_macro_f1 0.2772
época   7  train_loss 1.6437  val_loss 2.4250  val_macro_f1 0.2744
época   8  train_loss 1.5956  val_loss 2.5574  val_macro_f1 0.2747
época   9  train_loss 1.5322  val_loss 2.6363  val_macro_f1 0.2857
época  10  train_loss 1.4583  val_loss 2.8326  val_macro_f1 0.2884
época  11  train_loss 1.4252  val_loss 2.6796  val_macro_f1 0.2720
época  12  train_loss 1.4006  val_loss 2.8009  val_macro_f1 0.2790
época  13  train_loss 1.3302  val_loss 2.8592  val_macro_f1 0.2888
época  14  train_loss 1.2848  val_loss 2.8670  val_macro_f1 0.2840
época  15  train_loss 1.2455  val_loss 2.9060  val_macro_f1 0.2911
época  16  train_loss 1.2200  val_loss 3.0670  val_macro_f1 0.2947
época  17  train_loss 1.1814  val_loss 3.0000  val_macro_f1 0.2882
época  18  train_loss 1.1484  val_loss 3.0657  val_macro_f1 0.2900
época  19  train_loss 1.1344  val_loss 3.0616  val_macro_f1 0.3038
época  20  train_loss 1.0800  val_loss 3.2000  val_macro_f1 0.3024
época  21  train_loss 1.0698  val_loss 3.2152  val_macro_f1 0.2999
época  22  train_loss 1.0522  val_loss 3.3318  val_macro_f1 0.3017
época  23  train_loss 1.0340  val_loss 3.3009  val_macro_f1 0.2972
época  24  train_loss 1.0153  val_loss 3.2771  val_macro_f1 0.2935
época  25  train_loss 0.9984  val_loss 3.4044  val_macro_f1 0.3069
época  26  train_loss 0.9784  val_loss 3.2449  val_macro_f1 0.2952
época  27  train_loss 0.9801  val_loss 3.4457  val_macro_f1 0.3000
época  28  train_loss 0.9380  val_loss 3.5424  val_macro_f1 0.3027
época  29  train_loss 0.9204  val_loss 3.4987  val_macro_f1 0.2982
época  30  train_loss 0.9094  val_loss 3.5835  val_macro_f1 0.3035
época  31  train_loss 0.8994  val_loss 3.4881  val_macro_f1 0.3056
época  32  train_loss 0.8924  val_loss 3.6243  val_macro_f1 0.3070
época  33  train_loss 0.9004  val_loss 3.7621  val_macro_f1 0.3071
época  34  train_loss 0.8781  val_loss 3.7010  val_macro_f1 0.3079
época  35  train_loss 0.8440  val_loss 3.9467  val_macro_f1 0.3061
época  36  train_loss 0.8321  val_loss 3.9309  val_macro_f1 0.3070
época  37  train_loss 0.8134  val_loss 3.9533  val_macro_f1 0.3065
época  38  train_loss 0.8200  val_loss 3.8151  val_macro_f1 0.3007
época  39  train_loss 0.8306  val_loss 3.9992  val_macro_f1 0.3072
época  40  train_loss 0.7830  val_loss 4.0397  val_macro_f1 0.3115
época  41  train_loss 0.7754  val_loss 3.9509  val_macro_f1 0.3072
época  42  train_loss 0.7706  val_loss 4.0077  val_macro_f1 0.3036
época  43  train_loss 0.7648  val_loss 4.0652  val_macro_f1 0.3033
época  44  train_loss 0.7714  val_loss 3.9726  val_macro_f1 0.3054
época  45  train_loss 0.7856  val_loss 3.9445  val_macro_f1 0.3007
época  46  train_loss 0.7692  val_loss 3.9438  val_macro_f1 0.3037
época  47  train_loss 0.7354  val_loss 4.1584  val_macro_f1 0.3041
época  48  train_loss 0.7259  val_loss 4.1462  val_macro_f1 0.3089
época  49  train_loss 0.7188  val_loss 3.9952  val_macro_f1 0.3039
época  50  train_loss 0.6921  val_loss 4.2211  val_macro_f1 0.3071
Early stopping en la época 50 (mejor: 40)
MLP por defecto (val): macro-F1 0.3115, accuracy 0.4240, mejor época 40
"""