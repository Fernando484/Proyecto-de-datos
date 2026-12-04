#convierte los metadatos de cada proyecto en una tabla numérica para los modelos
#
# Variables:
#   - coste_log, contribucion_log: coste total y contribución de la UE
#   - duracion_meses: meses entre startDate y endDate.
#   - n_paises: número de países participantes, contado en countryContr
#     (formato "BE|318125.0 DE|175000.0 ...": un país por trozo).
#   - pais_XX: una columna por país coordinador (los más frecuentes en train)
#     y "pais_otros" para el resto.
#
# USO:
#   df, _ = normalizar_datos()
#   tr = np.load(SPLITS_PATH)["train_idx"]
#   X_meta = construir_metadatos(df, tr)   # una fila por proyecto, mismo orden que df
#   X_meta.iloc[tr], X_meta.iloc[val_idx], ...
# =============================================================================
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERICAS = ["coste_log", "contribucion_log", "duracion_meses", "n_paises"]


def contar_paises(x):
    """Cuenta los países de countryContr. Si está vacío, devuelve 0."""
    if not isinstance(x, str) or not x.strip():
        return 0
    return len(x.split())


def construir_metadatos(df, train_idx, n_top_paises=20):
    """Devuelve un DataFrame numérico con los metadatos de cada proyecto,
    en el mismo orden que df. Se ajusta solo con las filas de train_idx."""
    m = pd.DataFrame(index=df.index)

    # 1. Variables numéricas
    #    log1p(x) = log(1 + x): funciona también cuando el valor es 0
    m["coste_log"] = np.log1p(df["totalCost"].clip(lower=0))
    m["contribucion_log"] = np.log1p(df["ecMaxContribution"].clip(lower=0))
    m["duracion_meses"] = (df["endDate"] - df["startDate"]).dt.days / 30.44
    m["n_paises"] = df["countryContr"].apply(contar_paises)

    # 2. Huecos (p. ej. las 11 fechas que faltan): se rellenan con la
    #    mediana de TRAIN
    medianas = m.iloc[train_idx][NUMERICAS].median()
    m[NUMERICAS] = m[NUMERICAS].fillna(medianas)

    # 3. Escalado: media 0 y desviación 1, ajustado SOLO con train
    scaler = StandardScaler().fit(m.iloc[train_idx][NUMERICAS])
    m[NUMERICAS] = scaler.transform(m[NUMERICAS])

    # 4. País coordinador: una columna por cada uno de los países más
    #    frecuentes EN TRAIN; el resto va a "otros"
    pais = df["coordinatorCountry"].fillna("otros")
    top = pais.iloc[train_idx].value_counts().head(n_top_paises).index
    pais = pais.where(pais.isin(top), "otros")
    columnas_pais = [f"pais_{p}" for p in top] + ["pais_otros"]
    dummies = (pd.get_dummies(pais, prefix="pais", dtype=float)
                 .reindex(columns=columnas_pais, fill_value=0.0))

    return pd.concat([m, dummies], axis=1)