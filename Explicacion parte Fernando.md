## Qué es Word2Vec

Word2Vec es un método que representa **cada palabra como un vector denso de números** (normalmente 100–300 dimensiones), aprendido a partir de un corpus de texto. Se entrena con una idea sencilla: *las palabras que aparecen en contextos parecidos tienen significados parecidos*. Un pequeño modelo neuronal aprende a predecir una palabra a partir de las que la rodean (o al revés), y los pesos que aprende son los vectores.

Con esto, palabras relacionadas acaban con vectores cercanos aunque sean términos distintos, como `solar` y `photovoltaic`.

| | TF-IDF | Word2Vec |
|---|---|---|
| Dimensiones | Una por término (decenas de miles) | 100–300 |
| Vectores | Dispersos (casi todo ceros) | Densos |
| Significado de cada dimensión | Un término concreto | Ninguno individual |
| Palabras parecidas | Distintas, sin relación | Cercanas |
| Orden de las palabras | Se pierde | Se pierde al promediar |

Hay dos variantes de entrenamiento, **CBOW** (predice una palabra a partir de su contexto) y **skip-gram** (predice el contexto a partir de la palabra). No hace falta entender los detalles para usarlo.

## El problema: tenéis palabras, no documentos

Word2Vec da un vector por **palabra**, pero el clasificador necesita un vector por **proyecto**. Lo habitual, y lo que pide el plan, es **promediar los vectores de las palabras del documento**:

```
vector(doc) = media de vector(palabra) para cada palabra del documento
```

## Qué tienes que hacer

**1. Decidir y justificar cómo obtener los embeddings.** Hay dos opciones, y no son equivalentes:

- **Entrenar con vuestro corpus.** El vocabulario coincide con el vuestro y los términos técnicos están cubiertos, sin palabras fuera de vocabulario (OOV). El inconveniente es que 35.000 resúmenes es un corpus pequeño, y los vectores salen peor estimados.
- **Usar vectores preentrenados** (GloVe, fastText, `word2vec-google-news-300` vía `gensim.downloader`). Están muy bien estimados con miles de millones de palabras, pero les faltarán términos técnicos del dominio.

Si entrenas, el plan exige hacerlo **solo con train**. Con vectores preentrenados no hay ese problema, porque no han visto vuestros datos.

**2. Preprocesar el texto.** Para entrenar tus propios embeddings el preprocesamiento es opcional según el enunciado, pero conviene tokenizar y pasar a minúsculas. Tendrás que decidir qué haces con stopwords y lematización, y justificarlo. A hace el preprocesamiento de SpaCy para TF-IDF, así que podéis compartirlo.

**3. Construir el vector de documento.** Media de los vectores de sus palabras, como en esta versión del apéndice del enunciado:

```python
def doc_vector(tokens, kv, dim):
    vs = [kv[t] for t in tokens if t in kv]   # omite las palabras OOV
    return np.mean(vs, axis=0) if vs else np.zeros(dim)
```

**4. Tratar y documentar las OOV.** Decide qué hacer con las palabras que no están en el vocabulario (la opción más simple es ignorarlas) y **cuenta cuántos documentos se quedan sin ningún token válido**. Ese número hay que reportarlo.

**5. Estandarizar.** Los vectores medios tienen escalas muy distintas entre dimensiones, así que aplica `StandardScaler` **ajustado solo con train**.

**6. Después, la red de PyTorch** : un MLP sobre estos vectores, con búsqueda de hiperparámetros, early stopping y manejo del desbalance. Es una tarea aparte, y de momento solo necesitas la matriz de vectores.


## Tres trampas del plan que te afectan

- **Fuga de información:** entrenar Word2Vec o ajustar el scaler con todo el corpus antes de partir es el error más frecuente y el que más puntúa. Todo lo que se aprende de los datos se ajusta con train.
- **Documentos sin tokens válidos:** el código de arriba devuelve un vector de ceros en ese caso. Es una decisión que debe quedar escrita en el README.
- **El promedio diluye el contenido:** con resúmenes de 100–200 palabras funciona razonablemente, pero pierde el orden de las palabras. Esa limitación es una de las razones por las que existen los embeddings contextuales de C, y es buen material para la discusión.

Una decisión que te toca tomar ya es si entrenas con vuestro corpus o usas vectores preentrenados. Mi sugerencia sería probar ambas con una muestra pequeña, porque si las dos dan resultados parecidos, la discusión del README sale más rica. Si prefieres, te preparo el esqueleto del notebook con las dos opciones.

## Primero, una aclaración: el 300 no tiene que ver con el número de palabras

Los 300 números son la **dimensión de cada vector de palabra** de GloVe, es decir, cuántos números describen una palabra. No son 300 huecos para 300 palabras. Un resumen de 80 palabras y otro de 900 acaban igualmente en un vector de 300 números, así que un `summary` largo no supone ningún problema.

## Por qué se hace la media

Hay un problema práctico: cada documento tiene un número distinto de palabras, y el clasificador necesita entradas de **tamaño fijo**. La media resuelve eso:

- **Tamaño fijo.** Sea cual sea el número de vectores, la media sigue siendo un vector de 300 números.
- **Sin límite de longitud.** Admite cualquier cantidad de palabras.
- **No depende del orden**, lo cual aquí es aceptable porque el tema de un proyecto se deduce sobre todo de las palabras que usa.
- **Comparable entre documentos.** La media no crece con la longitud, así que un resumen largo y uno corto quedan en la misma escala.

## Por qué no otras opciones

| Alternativa | Problema |
|---|---|
| **Suma** de los vectores | El resultado crece con la longitud del documento, y los resúmenes largos dominarían. |
| **Concatenar** los vectores | Da tamaños distintos, y habría que truncar o rellenar con ceros hasta una longitud fija. |
| **Máximo por dimensión** | Se queda con los valores más extremos, y es más sensible al ruido. |
| **Media ponderada por TF-IDF** | Es válida y el apéndice del enunciado la menciona. Da más peso a las palabras raras, que son las más discriminativas, y probablemente mejoraría algo el resultado. |

La media simple es la opción más sencilla y la que pide el enunciado como base.

## Qué pasa con un summary muy largo

Se procesa sin truncar: se promedian todas sus palabras, aunque sean 600. El precio es la **dilución**: con más palabras, cada una pesa menos, y el vector se parece cada vez más a un "tema promedio" borroso. Si un resumen largo toca varios asuntos, la media los mezcla en un punto intermedio que no representa bien ninguno.

## Contraste con BERT

BERT sí tiene un límite: acepta como máximo **512 tokens**, y lo que pase de ahí hay que truncarlo o dividirlo en trozos. Por eso el enunciado pide a quien haga BERT que explique qué hace con los resúmenes largos. Con Word2Vec no hay que decidir nada, y eso se puede mencionar en el README al comparar las dos representaciones.

## Ejemplo:

Uso vectores de **3 dimensiones** con números inventados para poder hacer las cuentas a mano. En GloVe son 300, pero el procedimiento es idéntico.

##  Los vectores de las palabras (inventados)

| Palabra | dim 1 | dim 2 | dim 3 |
|---|---|---|---|
| solar | 0,8 | 0,1 | -0,2 |
| energy | 0,6 | 0,3 | 0,0 |
| panel | 0,4 | 0,2 | 0,2 |
| gene | -0,7 | 0,5 | 0,6 |
| therapy | -0,5 | 0,4 | 0,5 |

`grid` no está en el vocabulario, así que es una OOV.

## Documento A: "solar energy panel energy grid"

Tokens tras filtrar: `solar, energy, panel, energy, grid`.

1. `grid` es OOV y se omite. Quedan 4 vectores, y `energy` cuenta dos veces porque aparece dos veces.
2. La media se hace **columna a columna**:

| | solar | energy | panel | energy | Suma | ÷ 4 |
|---|---|---|---|---|---|---|
| dim 1 | 0,8 | 0,6 | 0,4 | 0,6 | 2,4 | **0,6** |
| dim 2 | 0,1 | 0,3 | 0,2 | 0,3 | 0,9 | **0,225** |
| dim 3 | -0,2 | 0,0 | 0,2 | 0,0 | 0,0 | **0,0** |

El vector del documento A es **[0,6; 0,225; 0,0]**. En vuestro código, `n_used = 4` y `n_total = 5`, porque `grid` cuenta como token pero no aporta vector.

## Documento B: "gene therapy"

| | gene | therapy | Suma | ÷ 2 |
|---|---|---|---|---|
| dim 1 | -0,7 | -0,5 | -1,2 | **-0,6** |
| dim 2 | 0,5 | 0,4 | 0,9 | **0,45** |
| dim 3 | 0,6 | 0,5 | 1,1 | **0,55** |

El vector de B es **[-0,6; 0,45; 0,55]**. Está lejos del de A, sobre todo en la primera y la tercera dimensión, que es justo lo que se busca: documentos de temas distintos acaban en puntos distintos.

## Documento C: mezcla de los dos temas

"solar energy panel gene therapy" tiene 5 palabras conocidas, y su media da:

| | Suma de los 5 | ÷ 5 |
|---|---|---|
| dim 1 | 0,8+0,6+0,4-0,7-0,5 = 0,6 | **0,12** |
| dim 2 | 0,1+0,3+0,2+0,5+0,4 = 1,5 | **0,30** |
| dim 3 | -0,2+0,0+0,2+0,6+0,5 = 1,1 | **0,22** |

El vector de C es **[0,12; 0,30; 0,22]**, un punto intermedio que no se parece a A ni a B. Es la **dilución**: cuando un documento mezcla varios temas, la media los promedia en una posición que no representa bien ninguno. Con 300 palabras de temas variados, el efecto es más acusado.

## Lo que muestra el ejemplo

- **El tamaño es siempre el mismo.** Los tres documentos tienen 5, 2 y 5 palabras, y los tres acaban con 3 números (300 en la realidad).
- **Las repeticiones pesan.** En A, `energy` aparece dos veces y tira del vector hacia sí. Sin la repetición, la dimensión 2 sería 0,2 y no 0,225.
- **Las OOV desaparecen.** `grid` no influye en el resultado, aunque sea una palabra del documento.
- **Se pierde el orden.** "gene therapy" y "therapy gene" dan exactamente el mismo vector.

## Resultados del Word2Vec con GloVe

Son buenos resultados: Word2Vec preentrenado cubre bien este corpus. Hay un matiz importante sobre lo que esas cifras **no** dicen.

## Qué significa cada número

**1 documento sin tokens válidos (de unos 32.000).** Es despreciable, y es la cifra que el plan pide reportar. Su vector es de ceros, y tras el `StandardScaler` se convierte en un punto atípico inocuo. Conviene mirar qué documento es, porque casi seguro es un resumen vacío o de pocas palabras.

**97,4 % de los tokens con vector.** La cobertura global y la media por documento coinciden (97,4 % y 97,4 %), así que no hay un grupo de documentos mal cubiertos arrastrando la media. Esto contradice la preocupación habitual con los vectores preentrenados de que "faltarán los términos técnicos": en volumen, faltan pocos.

**51.157 tipos OOV distintos.** Parece mucho, pero son palabras raras. Cada una aparece pocas veces (la más frecuente, `esrs`, solo 1.070 veces en todo el corpus), por eso pesan solo un 2,6 % de los tokens. Es la típica cola larga del vocabulario.

## El matiz: lo que falta es justo lo más informativo

La cobertura por **ocurrencias** engaña, porque las palabras OOV no son una muestra aleatoria. Mira la lista:

| Tipo de OOV | Ejemplos | Por qué falta |
|---|---|---|
| Términos científicos específicos | `crispr`, `organoids`, `perovskites`, `optogenetics`, `transcriptomics`, `neuromorphic`, `exascale` | Son jerga de su campo y poco frecuentes en Wikipedia |
| Términos posteriores al entrenamiento de GloVe | `covid`, `blockchain` | GloVe se entrenó con texto de alrededor de 2014 |
| Jerga administrativa de la UE | `esrs`, `msca`, `secondments`, `intersectoral`, `eimc` | Solo existe en este tipo de proyectos |
| Variantes ortográficas | `valorisation`, `bioeconomy` | Ortografía británica o palabras compuestas |
| Artefactos de tokenización | `spatio` | Viene de `spatio-temporal`: tu regex `[a-z]+` parte las palabras por el guion |

Los términos científicos son precisamente los que distinguen una categoría de otra: `crispr` y `organoids` identifican casi con seguridad un proyecto biomédico. El promedio conserva las palabras comunes, que son poco discriminativas, y pierde parte de las discriminativas. Por eso el rendimiento de Word2Vec puede quedar por debajo del de TF-IDF aunque la cobertura sea alta. TF-IDF sí conserva esas palabras raras, y esta es una hipótesis concreta que podéis contrastar en el README.

## Comprobaciones que merecen la pena

```python
cov = n_used / np.maximum(n_total, 1)
print(np.percentile(cov, [0, 1, 5, 50]))

i = int(np.where(n_used == 0)[0][0])
print(df["projectID"].iloc[i], n_total[i], repr(df["summary"].iloc[i])[:300])

# cobertura media por clase de nivel 2: ¿qué áreas pierden más vocabulario?
import pandas as pd
cov_clase = pd.Series(cov).groupby(df["y2"].to_numpy()).mean().sort_values()
print(cov_clase.head(10))
```

La última comprobación es la más útil. Si las clases con menor cobertura (probablemente biología y ciencias de la vida) coinciden con las de peor F1 por clase, tendrás una explicación respaldada por datos para el análisis de errores.

## Qué reportar en el README

- Modelo usado (`glove-wiki-gigaword-300`), con el preprocesamiento (minúsculas, regex, stopwords, longitud mayor que 2).
- Las cuatro cifras de arriba, indicando que se calcularon sobre todo el corpus filtrado.
- Cómo se tratan las OOV: se ignoran en el promedio.
- Una frase sobre qué tipo de palabras faltan y por qué, con la tabla anterior.

## Decisiones opcionales, si queréis mejorar

- **Guiones:** no partir las palabras compuestas, o probar variantes como `spatio-temporal`. Es un cambio pequeño y el efecto probablemente también.
- **Segundo modelo para comparar:** `word2vec-google-news-300` tiene un vocabulario de 3 millones de palabras y probablemente reduzca las OOV.
- **Entrenar el vuestro con train:** cubriría `crispr` y `organoids`, a costa de vectores peor estimados. Compararlo con el preentrenado es material para la discusión.

Ninguna es obligatoria. El apéndice del enunciado pide justificar la decisión y medir las OOV, y eso ya lo tienes. Lo que más puntúa es explicar con estos números por qué la representación funciona mejor o peor, sea cual sea el resultado.

Casi todo es correcto, pero hay un punto que conviene corregir: **el MLP no busca ni genera el vector de Word2Vec de los proyectos de validación y test**. Esos vectores ya existen antes de que el MLP aparezca.

## El orden real de las cosas

**Fase 1: representación (sin etiquetas y sin splits).** Cada `summary`, de todos los proyectos, se convierte en un vector de 300 números con GloVe, y el resultado es la matriz `X`. Con vectores preentrenados esto no aprende nada de vuestros datos. Es una transformación fija: las mismas palabras dan siempre los mismos vectores. Por eso se puede hacer de golpe para train, validación y test.

**Fase 2: partición.** `splits.npz` dice qué filas de `X` pertenecen a train, validación y test.

**Fase 3: entrenamiento del MLP, solo con las filas de train.** El MLP recibe `X_train` junto con las etiquetas reales `y_train`. Aprende qué patrones de 300 números corresponden a cada categoría.

**Fase 4: uso.** Para validación o test se toman **sus filas de `X`**, que ya estaban calculadas, y se pasan por la red ya entrenada. La red devuelve una categoría para cada proyecto. Las etiquetas reales de validación y test no se usan para predecir. Solo se usan después, para comparar y calcular el macro-F1.

```
summary ──► GloVe + media ──► vector de 300 ──┐
(todos)      (fijo, sin aprender)              │
                                               ▼
                      train:  vector + etiqueta  → la red aprende
                      val/test: solo el vector   → la red predice
                                                   (las etiquetas solo sirven para evaluar)
```

Un detalle: entre el vector y la red está el `StandardScaler`, ajustado con las filas de train y aplicado a las tres particiones.

## Cómo asigna la red una clase a un proyecto

Para un proyecto, la red recibe sus 300 números y los hace pasar por las capas. La última capa tiene **una neurona por categoría**, y cada una devuelve una puntuación (un logit):

| | Categoría A | Categoría B | Categoría C |
|---|---|---|---|
| Puntuación (logit) | 2,0 | 1,0 | 0,1 |

La softmax las convierte en probabilidades que suman 1:

| | A | B | C |
|---|---|---|---|
| Probabilidad | 0,66 | 0,24 | 0,10 |

La clase asignada es la de mayor probabilidad (A). Es el `argmax` del código. En vuestro caso, con unas 39 categorías de nivel 2 (compruébalo con `df["y2"].nunique()`), la capa de salida tiene 39 neuronas.

Qué hace que acierte: durante el entrenamiento, los pesos se ajustaron para que, ante vectores parecidos a los de los proyectos de energía de train, la neurona de "energía" diera una puntuación alta. En un proyecto nuevo, esos mismos pesos hacen que un vector parecido reciba una puntuación alta en esa categoría. Es generalizar por parecido, no consultar una tabla.

## Cómo salen las etiquetas de nivel 1 y de nivel 2

**No salen a la vez de una sola red.** Son dos problemas de clasificación separados, y cada uno exige su propio entrenamiento:

| | Nivel 2 | Nivel 1 |
|---|---|---|
| Etiqueta real usada para entrenar | `y2` | `y1` |
| Neuronas en la capa de salida | ≈ 39 | 6 |
| Entrada | La misma `X` | La misma `X` |

Cada proyecto del `df` tiene las dos etiquetas (`y1` e `y2`), calculadas de antemano en `labels.py` a partir del mismo código. Para el nivel 1, entrenas otra red igual con `y1` y obtienes otro modelo, con otras predicciones y otras métricas. Es lo que pide el enunciado: repetir la mejor configuración con las categorías de primer nivel.

Existe una alternativa, que es entrenar solo con `y2` y deducir el nivel 1 de la predicción. Cada categoría de nivel 2 pertenece a una única raíz, así que de una predicción de nivel 2 se deduce el nivel 1. Es un experimento válido y distinto, pero no es el del enunciado, y los resultados no coincidirían.

## Resumen en cuatro frases

- Los vectores de los 300 números se calculan una vez para todos los proyectos, sin etiquetas.
- El MLP aprende con los vectores y las etiquetas de train.
- Con validación y test, el MLP solo recibe los vectores y devuelve una categoría; las etiquetas reales se usan después para medir.
- Para cada nivel de la jerarquía se entrena una red distinta, con sus propias etiquetas y su propia capa de salida.

## Parte 1: qué es un MLP

MLP significa *Multi-Layer Perceptron* (perceptrón multicapa). Es la red neuronal más sencilla: una función que recibe unos números (tus 300) y devuelve otros (una puntuación por categoría). Esa función tiene muchos parámetros ajustables, y entrenar consiste en encontrar sus valores.

### La neurona

Una neurona hace tres cosas:

1. **Multiplica** cada entrada por un peso.
2. **Suma** todo y añade un número fijo llamado sesgo (*bias*).
3. Pasa el resultado por una **función de activación**.

Con tres entradas, como en el ejemplo de los 3 números:

```
salida = activación( w1·x1 + w2·x2 + w3·x3 + b )
```

Los pesos `w` y el sesgo `b` son los **parámetros**: empiezan con valores aleatorios y el entrenamiento los ajusta. Un peso grande y positivo significa "esta entrada importa mucho a favor de esta neurona", y uno negativo, "en contra".

### La capa

Una capa es un conjunto de neuronas que miran **las mismas entradas** y calculan cada una su propia salida. Una capa de 512 neuronas convierte 300 números en 512 números. Cada neurona de la capa aprende a detectar algo distinto.

### Apilar capas

Las salidas de una capa son las entradas de la siguiente. La red del código es:

```
300 números  →  capa de 512  →  capa de 256  →  capa de 39
(proyecto)       (oculta 1)      (oculta 2)       (salida: una por categoría)
```

Se llaman **capas ocultas** las intermedias, y **capa de salida** la última. Las 39 son una estimación de lo que vi en el baseline (unas 39 clases en el nivel 2).

### Por qué hace falta la función de activación

Sin activación, apilar capas no serviría de nada: una suma ponderada de sumas ponderadas es otra suma ponderada, y toda la red equivaldría a una sola capa. La activación mete una **no linealidad** que permite aprender relaciones más complejas. La que usa el código es **ReLU**:

```
ReLU(x) = max(0, x)     →     negativo se convierte en 0, positivo se queda igual
```

Es muy simple, barata de calcular y funciona bien en la práctica.

### La salida: de puntuaciones a probabilidades

La última capa no lleva activación y devuelve 39 números sin límite, llamados **logits** (por ejemplo `[2,1; -0,5; 0,3; ...]`). Para convertirlos en probabilidades se aplica **softmax**, que los transforma en números entre 0 y 1 que suman 1. La clase predicha es la de mayor probabilidad. En el código, la softmax va dentro de la función de pérdida durante el entrenamiento y se aplica explícitamente en `predict_proba`.

### Relación con la regresión logística

La regresión logística que ya ejecutaste **es un MLP sin capas ocultas**: 300 entradas conectadas directamente a 39 salidas. El MLP añade capas intermedias, lo que le permite aprender fronteras curvas en lugar de rectas.

| | Regresión logística | MLP del código |
|---|---|---|
| Parámetros | 300·39 + 39 = **11.739** | **≈ 295.000** |
| Fronteras entre clases | Lineales | No lineales |

Más capacidad no garantiza mejores resultados: con pocos datos puede memorizarlos (sobreajuste). Por eso el plan pide compararlos.

## Parte 2: cómo aprende

### Paso 1: medir el error con una función de pérdida

Se usa la **entropía cruzada** (*cross-entropy*): mira la probabilidad que el modelo asignó a la clase **correcta** y calcula `-ln(probabilidad)`.

| Probabilidad en la clase correcta | Pérdida |
|---|---|
| 0,70 | 0,36 (bien) |
| 0,05 | 3,00 (muy mal) |

Cuanto más segura está la red en una respuesta equivocada, más castigo recibe.

### Paso 2: saber hacia dónde mover los pesos

El **gradiente** indica, para cada peso, en qué dirección y cuánto cambia la pérdida si se mueve un poco. Calcularlo para los 295.000 pesos se hace con **retropropagación** (*backpropagation*), que PyTorch resuelve solo. Tú no escribes ninguna derivada.

### Paso 3: actualizar

Cada peso se mueve un poco en la dirección que reduce la pérdida. Es como bajar una colina con niebla: no ves el valle, pero notas hacia dónde baja el suelo bajo tus pies y das un paso. El tamaño del paso es la **tasa de aprendizaje** (*learning rate*, `lr`):

- Muy grande: te pasas del valle y no converges.
- Muy pequeña: tardas una eternidad.

El **optimizador** (aquí AdamW) es la regla concreta para dar los pasos. AdamW ajusta el paso de cada peso por separado y funciona bien casi sin tocarlo.

### Paso 4: repetir

Entrenar es repetir esos tres pasos muchas veces:

- **Lote** (*batch*): grupo de ejemplos (por ejemplo 256) con los que se calcula un paso. Usar lotes pequeños en lugar de todo el conjunto es más rápido y añade algo de ruido que ayuda.
- **Época**: una pasada completa por todos los datos de entrenamiento. Con unos 22.000 proyectos y lotes de 256 son unos 88 pasos por época.
- Se entrena durante muchas épocas (hasta 100 en el código).

### Parámetros frente a hiperparámetros

| | Parámetros | Hiperparámetros |
|---|---|---|
| Qué son | Pesos y sesgos | Capas, neuronas, dropout, `lr`, tamaño de lote... |
| Quién los fija | El entrenamiento | Tú |
| Cómo se eligen | Gradiente | Probando y mirando validación |

La búsqueda de hiperparámetros (`random_search`) existe porque no hay una regla para saber de antemano cuál es la mejor combinación.

## Parte 3: el sobreajuste y cómo se combate

Una red con 295.000 parámetros puede memorizar los 22.000 ejemplos de entrenamiento: la pérdida de train baja sin parar, pero con proyectos nuevos falla. Eso es **sobreajuste**, y el código usa tres defensas:

- **Dropout (`dropout=0.3`):** durante el entrenamiento apaga al azar el 30 % de las neuronas en cada paso. La red no puede depender de una neurona concreta y aprende patrones más robustos. Se desactiva al predecir.
- **Weight decay (`weight_decay`):** penaliza los pesos grandes, lo que empuja hacia soluciones más simples.
- **Early stopping (`patience=10`):** se evalúa cada época en validación y se guarda el mejor momento. Si pasan 10 épocas sin mejorar, se detiene y se recuperan los pesos de la mejor época. Por eso sirve la validación: es un conjunto que la red **nunca ve para aprender**.

### El desbalance: pesos de clase

Si una clase tiene 10 veces más ejemplos que otra, la red tiende a favorecer a la grande, porque equivocarse con ella cuesta más en total. Con `use_class_weights=True`, el error en una clase pequeña se multiplica por un peso mayor:

```
peso de la clase = (nº de ejemplos de train) / (nº de clases × ejemplos de esa clase)
```

Una clase con pocos ejemplos recibe un peso alto, y una muy frecuente, un peso bajo.

## Parte 4: qué es PyTorch

PyTorch es una librería para construir y entrenar redes neuronales. Te da tres cosas que no tendrías que programar a mano:

1. **Tensores** (`torch.Tensor`): arrays como los de NumPy, que además pueden vivir en una GPU y recordar las operaciones que se les aplicaron.
2. **Autograd:** calcula los gradientes automáticamente (`loss.backward()`).
3. **Módulos y optimizadores** (`nn`, `torch.optim`): bloques ya hechos (capas lineales, ReLU, dropout, AdamW).

El código mueve los datos entre NumPy (que usa scikit-learn y `eval.py`) y PyTorch con `torch.as_tensor` (a PyTorch) y `.cpu().numpy()` (de vuelta).

## Parte 5: el código, pieza por pieza

### `set_seed`

```python
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
```

Fija los generadores aleatorios. La inicialización de los pesos, el orden de los lotes y el dropout son aleatorios, y con la misma semilla obtienes el mismo resultado cada vez. Es necesario para la reproducibilidad.

### `encode_labels`

PyTorch necesita que las clases sean enteros de 0 a K-1, pero las vuestras son códigos como 49 o 23. Esta función construye el mapeo:

```python
classes = np.unique(y_all)                  # [10, 23, 27, 49, ...] ordenadas
indices = np.searchsorted(classes, y_subset) # 49 -> posición 3, etc.
```

`classes` se guarda para volver atrás: `classes[3]` devuelve 49. Hay que hacerlo antes de registrar resultados, o `eval.py` recibiría índices en lugar de códigos.

### `class MLP`: la red

```python
class MLP(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(512, 256), dropout=0.3):
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))   # capa: prev entradas -> h neuronas
            layers.append(nn.ReLU())            # activación
            layers.append(nn.Dropout(dropout))  # regularización
            prev = h
        layers.append(nn.Linear(prev, n_classes))   # capa de salida
        self.net = nn.Sequential(*layers)
```

- `__init__` **construye** la red: crea las capas y las junta en una secuencia. Con `hidden=(512, 256)` resulta `Linear(300→512), ReLU, Dropout, Linear(512→256), ReLU, Dropout, Linear(256→39)`.
- `nn.Linear(a, b)` es una capa con `a` entradas y `b` neuronas. Contiene la matriz de pesos y el sesgo.
- `forward` define lo que pasa al **usar** la red: `model(x)` hace pasar `x` por todas las capas.
- Hereda de `nn.Module`, y gracias a eso PyTorch sabe qué parámetros tiene y puede entrenarlos.

### `_make_loader`

```python
dataset = TensorDataset(X_tensor, y_tensor)
return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
```

Empareja cada fila de `X` con su etiqueta y construye un iterador que entrega los datos **por lotes**. `shuffle=True` baraja el orden en cada época, para que los lotes no sean siempre iguales.

### `_evaluate_val`

Calcula, sobre validación, la pérdida y el macro-F1 de la red actual:

```python
model.eval()
with torch.no_grad():
    logits = model(xb)
    loss = criterion(logits, yb).item()
    pred = logits.argmax(dim=1)
```

- `model.eval()` desactiva el dropout, porque al evaluar queremos la red completa.
- `torch.no_grad()` le dice a PyTorch que no guarde información para gradientes, lo que ahorra memoria y tiempo.
- `argmax(dim=1)` toma, para cada proyecto, la clase con mayor puntuación.

### `fit`: el entrenamiento

Primero la preparación:

```python
model = MLP(...).to(device)                      # crea la red; device = "cpu" o "cuda"
criterion = nn.CrossEntropyLoss(weight=weight)   # pérdida, con pesos de clase
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
loader = _make_loader(X_train, y_train, batch_size, shuffle=True)
```

Y el corazón, que se repite en casi todo entrenamiento de PyTorch:

```python
for xb, yb in loader:              # para cada lote
    optimizer.zero_grad()          # 1. borra los gradientes del paso anterior
    loss = criterion(model(xb), yb) # 2. predice y mide el error
    loss.backward()                # 3. calcula los gradientes (retropropagación)
    optimizer.step()               # 4. actualiza los pesos
```

Si no pusieras `zero_grad()`, los gradientes se acumularían de un lote al siguiente. Alrededor hay tres cosas más:

- `model.train()` al empezar cada época activa el dropout.
- Después de cada época se evalúa en validación y se guardan las curvas en `history`.
- El **early stopping**:

```python
if val_f1 > best_f1 + 1e-4:                       # ¿mejora de verdad?
    best_state = copy.deepcopy(model.state_dict()) # guarda una copia de los pesos
    sin_mejora = 0
else:
    sin_mejora += 1
    if sin_mejora >= patience: break              # paciencia agotada: para
model.load_state_dict(best_state)                 # recupera los mejores pesos
```

`state_dict()` es el diccionario con todos los pesos, y `deepcopy` hace una copia independiente. Sin copia, el diccionario seguiría cambiando durante el entrenamiento. El `+ 1e-4` evita contar como mejora una variación diminuta.

La función devuelve el modelo con los **mejores pesos, no los de la última época**.

### `predict_proba`

Pasa los datos por la red en trozos de 2.048 (para no saturar la memoria) y aplica `softmax` a los logits. Devuelve una matriz `(n, K)` de probabilidades. La predicción es `.argmax(axis=1)`.

### `random_search`

Para cada intento, elige al azar un valor de cada hiperparámetro (`rng.choice`), entrena una red entera con `fit` y anota el mejor macro-F1 de validación. Devuelve una tabla ordenada de mejor a peor.

| Hiperparámetro | Qué controla |
|---|---|
| `hidden` | Número y tamaño de las capas: más capacidad cuanto mayor |
| `dropout` | Fracción de neuronas apagadas: más regularización cuanto mayor |
| `lr` | Tamaño del paso |
| `weight_decay` | Penalización a los pesos grandes |
| `batch_size` | Ejemplos por paso |

Si lo cambias, mantén el espacio de búsqueda corto. Cada intento es un entrenamiento completo.

### El bloque `__main__`

Es el flujo de principio a fin que ya conoces: cargar `df`, cargar `X` desde la caché, comprobar los IDs contra `splits.npz`, ajustar el `StandardScaler` solo con train, convertir las etiquetas, entrenar con los valores por defecto y evaluar en validación con `eval.py`.

## Parte 6: el resumen en una frase por concepto

- **MLP:** capas de neuronas que multiplican, suman y aplican ReLU, hasta producir una puntuación por clase.
- **Entrenar:** repetir "predecir, medir el error, calcular gradientes, mover los pesos" sobre lotes de ejemplos.
- **Validación:** el conjunto que decide cuándo parar y qué hiperparámetros elegir, porque la red nunca aprende de él.
- **Test:** el conjunto que no se toca hasta el final.
- **PyTorch:** hace los gradientes y las actualizaciones por ti.

## Qué te conviene poder explicar en la presentación

El enunciado puntúa la defensa de tus decisiones, así que no hace falta que domines las matemáticas, pero sí responder con claridad a estas preguntas:

1. ¿Por qué un MLP y no solo regresión logística? *(más capacidad, fronteras no lineales; se compara con ella)*
2. ¿Por qué early stopping sobre macro-F1? *(es la métrica que se reporta y hay desbalance)*
3. ¿Para qué los pesos de clase y qué pasa sin ellos? *(compáralo y guárdalo)*
4. ¿Por qué la validación y el test son distintos? *(para que la elección de hiperparámetros no contamine la medida final)*
5. ¿Cómo sabes que no hay sobreajuste? *(curvas de entrenamiento y validación)*

## Interpretación de las gráficas obtenidas


La figura de pérdida compara la entropía cruzada sobre los datos de entrenamiento con la que se obtiene sobre los de validación, época a época. Cuanto más baja, mejor se ajustan las probabilidades predichas a la etiqueta real.

**Qué muestra cada curva**
- **Pérdida de entrenamiento:** mide cuánto aprende la red de los datos que ve. Casi siempre baja, y que baje solo indica que memoriza o ajusta mejor.
- **Pérdida de validación:** mide cuánto generaliza a datos que no ha visto. Es la que importa para decidir si el modelo es bueno.

**Patrones típicos y su lectura**

| Lo que ves | Diagnóstico | Qué hacer |
|---|---|---|
| Las dos bajan y se aplanan juntas, con poca distancia entre ellas | Buen ajuste | Nada |
| Entrenamiento baja, validación baja y luego **sube** | **Sobreajuste:** a partir de ahí memoriza ruido | Más dropout o `weight_decay`, red más pequeña, early stopping |
| Las dos siguen bajando al final | **Infraentrenamiento:** falta entrenar | Más épocas o `lr` mayor |
| Las dos se estancan en un valor alto | **Subajuste:** la red o la representación no dan más | Más capacidad o mejores características |
| Validación muy ruidosa y en zigzag | Pasos demasiado grandes o validación pequeña | Bajar `lr` o subir `batch_size` |

**Cómo leer la distancia entre las dos**
Esa distancia (*generalization gap*) indica cuánto sobreajusta. Un hueco pequeño que se mantiene estable es sano. Un hueco que crece época a época es sobreajuste. Con tu configuración por defecto lo viste claro: la validación subía desde la época 4 mientras el entrenamiento seguía bajando.

**Tres precauciones para tu caso**
1. **El entrenamiento puede quedar por encima de la validación sin que sea un error.** Con `dropout` la red entrena con neuronas apagadas y evalúa con todas. Además usas pesos de clase, así que la pérdida está ponderada y sus valores no son comparables con una entropía cruzada normal. Compara las curvas entre sí y no con un valor absoluto.
2. **La mejor época por pérdida y por macro-F1 no tiene por qué coincidir.** Tú eliges el modelo por macro-F1 de validación, no por pérdida. Es posible que la pérdida de validación empiece a subir antes de la época elegida mientras el macro-F1 sigue mejorando un poco, porque la pérdida penaliza la confianza de las probabilidades y el F1 solo mira la clase predicha. Si pasa, no es contradictorio y conviene explicarlo en el README.
3. **Una curva de validación plana cerca de la época 83 en el nivel 2** significa que ampliar `max_epochs` aportaría poco. Si sigue bajando hasta la época 100, entonces sí quedaba margen.

**Cómo redactarlo en el README**
Describe lo que ves (dónde se separan las curvas, en qué época cambia la tendencia), da la interpretación (sobreajuste, infraentrenamiento o buen ajuste) y relaciónala con tus decisiones: por qué elegiste ese `dropout`, ese `lr` y esa época. El enunciado pide que toda afirmación del análisis esté respaldada por una figura, así que cada frase debería poder comprobarse mirando la gráfica.

## Gráfica de nivel 2

La pérdida muestra sobreajuste, pero hay un matiz importante: **no es sobreajuste en cuanto a clasificación**.

**Lo que dice la gráfica de pérdida**
- La pérdida de validación toca su mínimo hacia la época 14 (alrededor de 2,28) y desde ahí sube de forma continua hasta más de 3,1, mientras la de entrenamiento sigue bajando hasta cerca de 1,1.
- La distancia entre las dos crece época a época. Eso es sobreajuste en el sentido de pérdida: la red se vuelve cada vez más segura de sus predicciones, también cuando se equivoca, y la entropía cruzada penaliza mucho esos errores confiados.

**Lo que dice la gráfica de macro-F1**
- El macro-F1 de validación **sigue subiendo** mientras la pérdida empeora: de 0,20 a 0,30 hacia la época 30, y hasta 0,32 hacia la 83.
- Esto es coherente. El F1 solo mira qué clase se predice, no cuánta confianza tiene la red. La red acierta algo más de casos aunque sus probabilidades estén peor calibradas.

Por eso la mejor época es la 83 y no la 14: elegiste el modelo por macro-F1, no por pérdida. Es una decisión válida, y conviene explicarla en el README, porque quien vea solo la pérdida pensaría que deberías parar en la época 14.

El macro-F1 se aplana y fluctúa a partir de la época 60 aproximadamente, entre 0,31 y 0,325. Las diferencias entre épocas son pequeñas y probablemente ruido, así que la época 83 no es especialmente mejor que la 75 o la 90. No presentes esa época como un óptimo preciso.

**Cómo redactarlo**
Una formulación fiel sería: «La pérdida de validación alcanza su mínimo en torno a la época 14 y después aumenta, señal de que la red pasa a estar sobreconfiada, mientras que el macro-F1 de validación sigue mejorando de forma lenta hasta la época 83. Se eligió el modelo por macro-F1, que es la métrica de interés».

Si quieres comprobar la idea de la sobreconfianza con datos y no solo con la forma de la curva, puedes comparar la confianza media de las predicciones correctas con la de las incorrectas en validación. No es obligatorio para el plan, pero sí un análisis que refuerza esa afirmación.