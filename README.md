# Proyecto-de-datos
Proyecto de la asignatura de Tratamiento de Datos

Clasificamos 31.982 resúmenes de proyectos europeos H2020 en las áreas del
vocabulario EuroSciVoc (39 clases en el nivel 2 y 6 en el nivel 1), con la
metodología de la asignatura: partición fija 70/15/15, hiperparámetros en
validación, test una sola vez y macro-F1 con intervalos de confianza.

**Resultado principal (test, macro-F1 del nivel 2):** TF-IDF + regresión
logística 0,418; Word2Vec + MLP 0,342; BERT congelado 0,296; fine-tuning de
BERT 0,428 y de SciBERT 0,444. El fine-tuning supera claramente a los embeddings
congelados y solo iguala a TF-IDF en el nivel fino (sección 3.2).

**Contenido:** 1 Datos · 2 Modelos · 3 Evaluación y comparaciones ·
4 Extensión (metadatos, BERT vs SciBERT) · 5 Análisis de errores ·
6 Conclusiones y limitaciones.

## 1. Datos y construcción de la etiqueta

### 1.1 Datos
El conjunto original contiene 35.378 proyectos H2020 con 19 variables. El
texto de entrada es `summary`; la etiqueta se obtiene de
`euroSciVocCode`.

### 1.2 Construcción de la etiqueta
Siguiendo el enunciado, la etiqueta es el ancestro de **segundo nivel** de la
jerarquía EuroSciVoc del **primer** código de cada proyecto que llegue a ese
nivel (`src/labels.py`). Los proyectos se reparten así:

| Grupo | Proyectos |
|---|---|
| Sin ningún código (`euroSciVocCode` vacío) | 3.326 |
| Con códigos, pero ninguno llega a nivel 2 | 70 |
| **Con etiqueta de nivel 2** | **31.982** |
| Total | 35.378 |

Se conserva el **90,401 %** de los proyectos, frente al ≈ 90,31 % que indica
el enunciado (algunos proyectos más). Comprobamos la jerarquía de
`SciVocCodes.xlsx`, los códigos repetidos, los códigos ausentes y una regla
más estricta para el nivel 2, sin encontrar la causa. Las clases son las
esperadas (6 en el nivel 1 y 39 en el nivel 2), por lo que damos la etiqueta
por válida. Detalle en `notebooks/comprobacion_labels.ipynb`.

### 1.3 Partición train / validación / test
Partición estratificada por la clase de nivel 2, con semilla fija (42) y
proporciones 70/15/15, guardada en `data/splits.npz` para que todos los
modelos usen los mismos proyectos: **22387** de entrenamiento, **4797** de
validación y **4798** de test (lo hemos comprobado al ejecutar splits.py). La clase más pequeña tiene solo 9 proyectos,
así que sus métricas en test serán muy ruidosas.

### 1.4 Distribución de las clases y baseline
La etiqueta de nivel 2 tiene **39 clases** muy desbalanceadas: la mayoritaria
(*biological sciences*) tiene 3.464 proyectos (10,83 %) y la minoritaria
(*other medical sciences*) solo 9, una razón de desbalance de **384,9**.

![Distribución de clases de nivel 2](figures/distribucion_clases.png)

| Baseline (siempre la clase mayoritaria) | Valor |
|---|---|
| Accuracy | 0,1083 |
| Macro-F1 | 0,0050 |

Un clasificador que siempre predijera la clase mayoritaria tendría un
accuracy de 0,108 pero un macro-F1 inferior a 0,01, porque acierta solo una
de las 39 clases. Por eso hemos decidido utilizar **macro-F1 y el desglose por clase** como
métricas principales, y no solo el accuracy. Cualquier modelo debe superar
este baseline.


### 1.5 Estadísticas descriptivas

**Longitud de los resúmenes.** La media es de 265 palabras (mediana 276) y el
90 % de los resúmenes tiene entre 172 y 307 palabras. Solo el 0,06 % supera
las 400 palabras.

![Longitud de los resúmenes](figures/longitud_resumenes.png)

*Por tanto*, casi ningún resumen requiere un tratamiento especial por longitud,
aunque la longitud en tokens depende del tokenizador de cada modelo, el truncamiento a 512 tokens se trata en las secciones 2.2 y 2.4.

**Proyectos por año de inicio.** El programa arranca en 2014 con 380
proyectos, se mantiene entre 4.300 y 5.600 por año de 2015 a 2021 (máximo en
2019) y cae en 2022 (917) y 2023 (3).

![Proyectos por año](figures/proyects_per_year.png)

*Por tanto*, la mayor parte de los datos se concentra en 2015-2021 y los
últimos años son colas del programa, no una carencia de datos.

**Países coordinadores.** Seis países (UK, ES, DE, FR, IT y NL) coordinan el
63,6 % de los proyectos y los quince primeros, el 89,4 %.

![Países coordinadores](figures/top15_paises.png)

*Por tanto*, el conjunto está concentrado en pocos países.

### 1.6 Análisis preliminar del texto

**Palabras más frecuentes.** Las más repetidas en el conjunto (*project*,
*new*, *research*, *based*, *data*, *development*...) son genéricas y
aparecen en todas las clases, por lo que no ayudan a distinguirlas. Además
hay variantes de una misma palabra (*develop* / *development*, *use* /
*using*, *innovation* / *innovative*).

![Palabras más frecuentes](figures/palabras_freqs.png)

*Por tanto*, en el preprocesamiento de TF-IDF lematizamos y descartamos las
palabras que aparecen en demasiados documentos (`max_df`).

**Vocabulario por clase.** Comparamos cuatro clases muy distintas:

![Nubes de palabras por clase](figures/nubes_por_clase.png)

Cada clase tiene términos propios: *patient*, *treatment*, *disease* y
*cancer* en *clinical medicine*; *data*, *software* y *network* en
*computer and information sciences*; *SME*, *innovation* y *service* en
*economics and business*; y *material*, *catalyst*, *protein* y *polymer* en
*chemical sciences*. Aun así, palabras como *market*, *system* o *develop*
aparecen en las cuatro.

*Por tanto*, el texto contiene información para distinguir las clases, lo que
justifica el problema de clasificación, aunque parte del vocabulario es común
a todas.

## 2. Representaciones y modelos

### 2.1 TF-IDF

**Preprocesamiento** (`src/preprocess.py`). Se aplica solo a TF-IDF; los
embeddings contextuales usan el texto original sin preprocesar. Usamos el
resumen (`summary`), igual que el resto de representaciones, y SpaCy con el
modelo `en_core_web_sm`:

| Decisión | Motivo |
|---|---|
| Minúsculas | *Energy* y *energy* son la misma palabra |
| Eliminar stopwords | Palabras como *the* u *of* no distinguen clases |
| Lematizar | El EDA mostró muchas variantes de una misma palabra (*develop* / *development*) |
| Solo palabras alfabéticas de 3 o más letras | Elimina números, signos y restos sueltos |

Procesar los 31.982 resúmenes tarda unos 13 minutos en Google Colab, por lo
que el texto limpio se guarda en un fichero intermedio (no incluido en el
repositorio) para no repetirlo.

Observamos dos limitaciones: algunas palabras ya vienen pegadas en el texto
original (*promotewalking*, *overcomebarriers*), y el lematizador no siempre
es coherente (*walk* y *walking* pueden quedar como términos distintos, según
la función de la palabra en la frase).

**Vectorización.** `TfidfVectorizer` con `min_df=5` (descarta términos que
aparecen en menos de 5 documentos, como erratas y palabras pegadas) y
`max_df=0.5` (descarta los que aparecen en más de la mitad, como las palabras
genéricas vistas en el EDA). El vocabulario y los pesos IDF se ajustan
**solo con train**; validación y test solo se transforman. El vocabulario
resultante tiene **16.990 términos**. Tras el ajuste (indicado abajo), la configuración final usa también bigramas y sublinear_tf, con un vocabulario de 111.262 términos.

**Clasificador y ajuste de hiperparámetros.** Comparamos regresión logística
y SVM lineal (`LinearSVC`), ambos con `class_weight="balanced"` para dar más
peso a las clases pequeñas. Probamos varios valores de `C` (la fuerza de la
regularización) y elegimos por **macro-F1 en validación**, sin usar test:

| Modelo | C | Val macro-F1 | Val accuracy |
|---|---|---|---|
| **Regresión logística** | **10** | **0,3861** | **0,5041** |
| Regresión logística | 1 | 0,3793 | 0,4726 |
| SVM lineal | 1 | 0,3787 | 0,4961 |
| SVM lineal | 0,1 | 0,3761 | 0,4847 |
| Regresión logística | 30 | 0,3727 | 0,4897 |
| Regresión logística | 100 | 0,3603 | 0,4759 |
| SVM lineal | 10 | 0,3265 | 0,4367 |

La regresión logística con C=10 obtiene el mejor resultado; con valores
mayores de `C` el rendimiento baja por sobreajuste. Las diferencias entre las
cuatro mejores configuraciones (0,376–0,386) son pequeñas y la elección se apoya solo en validación, no la consideramos concluyente frente a la SVM.

**Ajuste del TF-IDF.** Con la regresión logística (C=10) fija, probamos
variantes del TF-IDF cambiando un parámetro cada vez, y después combinando
las que mejoraban:

| Variante | Vocabulario | Val macro-F1 | Val accuracy |
|---|---|---|---|
| **Bigramas + `sublinear_tf`** | 111.262 | **0,4078** | **0,5380** |
| Bigramas | 111.262 | 0,3960 | 0,5249 |
| Bigramas + `sublinear_tf` + `min_df=2` | 424.423 | 0,3956 | 0,5320 |
| `min_df=2` | 32.072 | 0,3952 | 0,5080 |
| `sublinear_tf` | 16.990 | 0,3933 | 0,5124 |
| Partida (`min_df=5`, `max_df=0.5`) | 16.990 | 0,3861 | 0,5041 |
| `min_df=10` | 11.401 | 0,3835 | 0,4997 |
| `max_df=0.3` | 16.978 | 0,3828 | 0,5053 |

Añadir bigramas (parejas de palabras como *breast cancer*) y atenuar las
repeticiones (`sublinear_tf`) mejora el resultado, y las dos mejoras se suman.
Ampliar el vocabulario con `min_df=2` no ayuda: multiplica por cuatro el
número de términos y empeora. `max_df` apenas influye: pasar de 0,5 a 0,3 solo
elimina 12 términos, porque tras quitar las stopwords casi ninguna palabra
aparece en más del 30 % de los resúmenes.

**Configuración final:** `TfidfVectorizer(min_df=5, max_df=0.5,
ngram_range=(1, 2), sublinear_tf=True)` y regresión logística con C=10.

### 2.2 Embeddings BERT congelados + regresión logística

Sobre los vectores de BERT base (`bert-base-uncased`, media de los tokens, 768
dimensiones, generados con GPU en colab sobre el texto sin preprocesar) entrenamos la
misma regresión logística que con TF-IDF, con `class_weight="balanced"` y los
vectores estandarizados con las medias de train. Elegimos `C` en validación
entre 0,001 y 10: el mejor fue C=0,01 (macro-F1 de validación 0,302), que se
mantuvo para el nivel 1. Los pesos de BERT permanecen congelados.
Los embeddings no están en el repositorio por su tamaño y el
código está en `notebooks/3_bert_sklearn.ipynb`.

**Cómo se obtiene el vector por documento.** Cada resumen se pasa por el
Transformer *encoder-only* y se obtiene un vector oculto por token. Para
convertirlo en un único vector por documento usamos **mean pooling** (media
aritmética de los vectores de todos los tokens, ignorando el padding). No
usamos el token `[CLS]` porque en modelos congelados (sin fine-tuning) ese
vector no está entrenado para resumir frases completas.

**Textos largos.** Los resúmenes se truncan a **512 tokens** (límite de
entrada de BERT); los tokens que exceden ese límite se descartan. Según el EDA
(sección 1.5), solo el 0,06 % de los resúmenes supera las 400 palabras, por lo
que el truncamiento afecta a muy pocos proyectos.


### 2.3 Word2Vec (GloVe) + MLP

**Representación** (`src/w2v_features.py`). Usamos vectores de palabras
**preentrenados** (GloVe de 300 dimensiones, `glove-wiki-gigaword-300`,
descargados con `gensim.downloader`) en lugar de entrenarlos con nuestro
corpus: 35.000 resúmenes son pocos para estimar buenos embeddings, mientras
que GloVe se entrenó con unos 6.000 millones de palabras de Wikipedia y
Gigaword. Como no se aprende nada de nuestros datos, esta
representación no introduce fuga de información entre particiones.

El preprocesamiento es propio de esta representación y más simple que el de
TF-IDF:

| Decisión | Motivo |
|---|---|
| Minúsculas | El vocabulario de GloVe está en minúsculas |
| Solo palabras formadas por letras (`[a-z]+`) de 3 o más letras | Elimina números, signos y restos sueltos |
| Eliminar stopwords inglesas | Palabras como *the* u *of* no distinguen clases |
| No lematizar | GloVe ya trae un vector para cada forma, y las formas de una misma palabra tienen vectores muy parecidos, porque aparecen en contextos similares durante el preentrenamiento.|

El vector de un documento es la **media de los vectores de sus palabras**.
Las palabras fuera de vocabulario (OOV) se **omiten** y un documento sin
ninguna palabra con vector queda con un vector de ceros. El resultado es una
matriz de 31.982 × 300 que se guarda en disco para no recalcularla. Antes de
entrar en la red se estandariza con un `StandardScaler` ajustado **solo con
train**.

| Cobertura del vocabulario | Valor |
|---|---|
| Documentos sin ninguna palabra con vector | 1 |
| Palabras con vector (global) | 97,42 % |
| Cobertura media por documento | 97,41 % |
| Tipos de palabra OOV distintos | 51.157 |

La cobertura es alta, pero los OOV no son aleatorios. Los más frecuentes son
siglas del propio programa (*ESRs*, *MSCA*, *secondments*), términos posteriores
a GloVe (*COVID*, *blockchain*, *bioeconomy*) y vocabulario técnico (*CRISPR*,
*organoids*). Además, la tokenización separa las palabras con guion
(*spatio-temporal* queda en *spatio* y *temporal*), y *spatio* aparece también
como OOV. Es decir, parte del vocabulario especializado que podría ayudar a
distinguir clases queda fuera del promedio. Otra limitación es que la media
cuenta cada aparición por igual, destruye el orden de las palabras y diluye el
contenido de los resúmenes largos. A continuación se muestra una lista con las 20 OOV más frecuentes ordenadas por su número de apariciones.

| Posición | Palabra OOV | Apariciones |
|---|---|---|
| 1 | esrs | 1.070 |
| 2 | crispr | 472 |
| 3 | intersectoral | 427 |
| 4 | secondments | 425 |
| 5 | covid | 310 |
| 6 | msca | 258 |
| 7 | blockchain | 258 |
| 8 | bioeconomy | 250 |
| 9 | organoids | 247 |
| 10 | spatio | 202 |
| 11 | valorisation | 195 |
| 12 | transcriptomics | 189 |
| 13 | exascale | 177 |
| 14 | transcriptomic | 164 |
| 15 | perovskites | 155 |
| 16 | phenotyping | 150 |
| 17 | eimc | 145 |
| 18 | optogenetic | 135 |
| 19 | neuromorphic | 133 |
| 20 | optogenetics | 131 |

**Modelo** (`src/mlp_w2v.py`). Red totalmente conectada en PyTorch: capas
lineales con ReLU y *dropout*, y una capa final con tantas salidas como clases
(39 en el nivel 2, 6 en el nivel 1). Entrenamiento:

- Pérdida de entropía cruzada con **pesos de clase** inversamente
  proporcionales a su frecuencia en train, el equivalente a
  `class_weight="balanced"` de los modelos anteriores.
- Optimizador AdamW con mini-lotes.
- **Early stopping** sobre el macro-F1 de validación (paciencia de 10 épocas,
  máximo 100): nos quedamos con los pesos de la mejor época.
- Semilla fija (42).

**Búsqueda de hiperparámetros.** Solo con train y validación; el test no
interviene. Espacio de búsqueda (324 combinaciones):

| Hiperparámetro | Valores |
|---|---|
| Capas ocultas | (256), (512), (512, 256), (1024, 512) |
| Dropout | 0,1 · 0,3 · 0,5 |
| Tasa de aprendizaje | 1e-3 · 3e-4 · 1e-4 |
| Weight decay | 0 · 1e-4 · 1e-2 |
| Tamaño de lote | 128 · 256 · 512 |

Probamos **20 combinaciones aleatorias** con una semilla. Como la diferencia
entre las mejores puede ser ruido de inicialización, reentrenamos las tres
mejores con **tres semillas** y elegimos la de mayor media:

| Configuración | Capas | Dropout | LR | Weight decay | Lote | Val macro-F1 (3 semillas) |
|---|---|---|---|---|---|---|
| A | (512) | 0,1 | 3e-4 | 1e-4 | 256 | 0,3219 ± 0,0043 |
| B | (1024, 512) | 0,1 | 3e-4 | 1e-2 | 256 | 0,3219 ± 0,0030 |
| **C (elegida)** | **(512)** | **0,5** | **1e-4** | **0** | **128** | **0,3224 ± 0,0028** |
| Por defecto (sin ajustar) | (512, 256) | 0,3 | 1e-3 | 1e-4 | 256 | 0,3115 (1 semilla) |

Las 20 combinaciones dan entre 0,296 y 0,328 de macro-F1 de validación. Las
tres finalistas se diferencian en 0,0005, mucho menos que la desviación entre
semillas (0,003–0,004), por lo que **son indistinguibles** y la elegida es una
más entre varias equivalentes. La mejora respecto a la configuración por
defecto (+0,013 en validación) es también pequeña. Más capacidad no ayuda: cinco
de las seis mejores combinaciones de la búsqueda tienen una sola capa oculta,
y cinco de las seis peores tienen dos. 

**Resultados.** La configuración elegida en el nivel 2 se reutiliza sin
cambios en el nivel 1, como pide el enunciado. Sus hiperparámetros no se han
optimizado para 6 clases.

| Nivel | Mejor época | Val macro-F1 | Val accuracy | Test macro-F1 [IC 95 %] | Test accuracy |
|---|---|---|---|---|---|
| 2 (39 clases) | 83 | 0,3241 | 0,4198 | 0,3423 [0,3200, 0,3620] | 0,4360 |
| 1 (6 clases) | 44 | 0,5922 | 0,6289 | 0,5938 [0,5758, 0,6109] | 0,6359 |

El macro-F1 en test queda algo por encima del de validación, pero la
diferencia está dentro de la incertidumbre del test, así
que no hay señal de que la elección de hiperparámetros haya sobreajustado la
validación. El MLP supera con claridad al baseline y a BERT congelado, pero
queda por debajo de TF-IDF.

**Curvas de aprendizaje.** Nivel 2, configuración elegida:

![Curvas de aprendizaje del MLP, nivel 2](figures/mlp_w2v_curvas_nivel2.png)

La pérdida de entrenamiento baja de forma continua hasta cerca de 1,1 y la de
validación toca su mínimo en torno a la época 14 (≈ 2,3) y después **sube**
hasta superar 3,1: la red se vuelve cada vez más segura de sus predicciones,
también cuando se equivoca. Es un sobreajuste en términos de pérdida, aunque
el dropout alto y el aprendizaje lento lo suavizan: con la configuración por
defecto (sin ajustar los hiperparámetros) la pérdida de validación llegaba a 4,2 en la época 50. Sin embargo, el
**macro-F1 de validación sigue mejorando** despacio (de 0,20 a 0,32), porque
la métrica solo mira qué clase se predice y no con cuánta confianza. Por eso
elegimos la época por macro-F1 y no por pérdida. Entre las épocas 60 y 93 el
macro-F1 oscila entre 0,31 y 0,325, así que la época 83 no es un óptimo
preciso. El entrenamiento terminó en la época 93 por early stopping (83 más
10 de paciencia), antes del máximo de 100.

![Curvas de aprendizaje del MLP, nivel 1](figures/mlp_w2v_curvas_nivel1.png)

El patrón es el mismo que en el nivel 2, pero más suave. La pérdida de
entrenamiento baja de 1,25 a ≈ 0,65. La de validación se aplana en torno a
0,90 entre las épocas 12 y 22 aproximadamente y después sube despacio hasta
≈ 1,00, es decir, un 11 % por encima de su mínimo (en el nivel 2 era un 36 %):
hay sobreajuste en la pérdida, pero moderado. El macro-F1 de validación sigue
mejorando de 0,51 a 0,59 y alcanza su máximo (0,5922) en la época 44, mucho
después del mínimo de la pérdida, por lo que aquí también elegimos la época por
macro-F1. El
entrenamiento terminó en la época 54 por early stopping (44 más 10 de
paciencia). La configuración elegida para 39 clases funciona razonablemente
con 6.

### 2.4 Fine-tuning con Transformers (BERT y SciBERT) 

Además de usar BERT como extractor de características congelado, hemos
entrenado por fine-tuning dos modelos de Hugging Face: `bert-base-uncased`
(genérico) y `allenai/scibert_scivocab_uncased` (SciBERT, especializado en
texto científico). En este caso los pesos del Transformer se actualizan con
las etiquetas del problema, a diferencia de la sección 2.2.

**Hiperparámetros.** Se usaron los mismos para ambos modelos y ambos niveles:

| Hiperparámetro | Valor |
|---|---|
| Learning rate | 2e-5 |
| Batch size (train / eval) | 8 |
| Épocas | 4 |
| Weight decay | 0,01 |
| Evaluación | Por época |
| Mejor modelo según | Macro-F1 de validación |
| Precisión mixta | `fp16=True` (GPU de Colab) |
| Semilla | 42 |

**Textos largos.** Al igual que en los embeddings congelados, los resúmenes
se **truncan a 512 tokens** durante el fine-tuning. No se hace *chunking*:
los tokens que exceden el límite se descartan.

**Tiempo de entrenamiento.** Cada fine-tuning tardó aproximadamente **1
hora** en Google Colab con GPU T4.

**Resultados.** Se entrenaron y evaluaron cuatro combinaciones (modelo ×
nivel):

| Modelo | Nivel | Clases | Eval Loss | **F1 Macro (test)** | **Accuracy (test)** |
|---|---|---|---|---|---|
| BERT base | Nivel 1 | 6 | 0,9220 | **0,6845** | **0,7286** |
| SciBERT | Nivel 1 | 6 | 0,8768 | **0,6790** | **0,7282** |
| BERT base | Nivel 2 | 39 | 1,4956 | **0,4276** | **0,6109** |
| SciBERT | Nivel 2 | 39 | 1,5189 | **0,4442** | **0,6048** |


**Interpretación.** Estos valores son de **test** (evaluación única por modelo).
Con 6 clases en nivel 1, BERT y SciBERT dan prácticamente el mismo resultado (0,6845 frente
a 0,6790). Con 39 clases SciBERT queda algo por encima (0,4442 frente a 0,4276),
pero la diferencia no es significativa según el bootstrap pareado (sección 3.2),
igual que ocurría con los embeddings congelados (sección 4.2). No hay, por
tanto, evidencia de que el vocabulario científico de SciBERT aporte nada una vez
ajustados los pesos.



### Figuras del fine-tuning

A continuación se muestran las curvas de pérdida (train vs validación) y las
curvas de métricas (F1 Macro y Accuracy por época) para cada combinación:

**BERT base — Nivel 1 (6 clases)**

   ![Curva de pérdida — BERT nivel 1](figures/trainvsvalidationT1B.jpg)
   ![F1 Macro y Accuracy — BERT nivel 1](figures/F1vsaccuracyT1B.png)

**SciBERT — Nivel 1 (6 clases)**

  ![Curva de pérdida — SciBERT nivel 1](figures/trainvsvalidationT1S.jpg)
  ![F1 Macro y Accuracy — SciBERT nivel 1](figures/F1vsaccuracyT1S.png)


**BERT base — Nivel 2 (39 clases)**

   ![Curva de pérdida — BERT nivel 2](figures/trainvsvalidationT2B.jpg)
   ![F1 Macro y Accuracy — BERT nivel 2](figures/F1vsaccuracyT2B.png)


**SciBERT — Nivel 2 (39 clases)**

   ![Curva de pérdida — SciBERT nivel 2](figures/trainvsvalidationT2S.jpg)
   ![F1 Macro y Accuracy — SciBERT nivel 2](figures/F1vsaccuracyT2S.png)


En las cuatro combinaciones la pérdida de entrenamiento baja de forma continua,
mientras que la de validación deja de mejorar después de la primera o segunda época
y después se mantiene o sube: el modelo empieza a sobreajustar. Por eso conservamos
el punto con mejor macro-F1 de validación y no el de la última época. Las curvas
de F1 y accuracy por época permiten ver en qué época se alcanza ese máximo.

## 3. Protocolo de evaluación

- **Partición:** 70/15/15 estratificada (sección 1.3), la misma para todos los
  modelos.
- **Selección de modelos:** todos los hiperparámetros se eligen por macro-F1
  en validación. El test se usa **una sola vez** por modelo final.
- **Métricas:** macro-F1 (principal), accuracy y F1 por clase (`src/eval.py`).
- **Incertidumbre:** intervalo de confianza del 95 % del macro-F1 en test,
  con bootstrap de 1.000 remuestreos (`src/significance.py`).
- **Criterio de diferencia significativa:** dos modelos se comparan con un
  bootstrap pareado (los mismos proyectos remuestreados para ambos). La
  diferencia se considera significativa si su intervalo del 95 % no contiene
  el 0. Como referencia, el intervalo de un modelo individual tiene una
  anchura de unos ±0,02 de macro-F1, así que diferencias menores de unos
  2 puntos no deben interpretarse sin esta prueba.

| Modelo (test) | Nivel 2: macro-F1 [IC 95 %] | Nivel 1: macro-F1 [IC 95 %] |
|---|---|---|
| Baseline (clase mayoritaria) | 0,0050 [0,0046, 0,0054] | 0,0938 [0,0913, 0,0962] |
| Solo metadatos (regresión logística) | 0,0168 [0,0129, 0,0206] | — |
| TF-IDF + regresión logística | 0,4178 [0,3934, 0,4356] | 0,6530 [0,6328, 0,6711] |
| Word2Vec (GloVe) + MLP | 0,3423 [0,3200, 0,3620] | 0,5938 [0,5758, 0,6109] |
| BERT genérico (congelado) + regresión logística | 0,2957 [0,2799, 0,3094] | 0,5775 [0,5601, 0,5932] |
| SciBERT (congelado) + regresión logística | 0,2873 [0,2714, 0,2999] | 0,5644 [0,5476, 0,5800] |
| Fine-tuning BERT (genérico) | 0,4276 [0,4016, 0,4485] | **0,6845 [0,6637, 0,7033]** |
| Fine-tuning SciBERT | **0,4442 [0,4191, 0,4643]** | 0,6790 [0,6579, 0,6980] |

*Word2Vec (GloVe de 300 dimensiones) + MLP (descrito en la sección 2.3).*

TF-IDF supera de forma significativa al baseline (+0,413, IC [0,388, 0,430])
y al clasificador de metadatos (+0,401, IC [0,377, 0,419]).

### 3.1 Comparación de representaciones

En los dos niveles el orden es **TF-IDF > Word2Vec > BERT**, y todas las
diferencias son significativas según el bootstrap pareado:

| Diferencia de macro-F1 (test) | Nivel 2 [IC 95 %] | Nivel 1 [IC 95 %] |
|---|---|---|
| TF-IDF − Word2Vec | +0,076 [+0,050, +0,097] | +0,059 [+0,044, +0,076] |
| TF-IDF − BERT | +0,122 [+0,101, +0,141] | +0,076 [+0,058, +0,092] |
| Word2Vec − BERT | +0,047 [+0,030, +0,065] | +0,016 [+0,003, +0,030] |

El ranking **no cambia** al pasar al primer nivel, pero las diferencias se
reducen, sobre todo entre Word2Vec y BERT, cuya diferencia en el nivel 1 apenas
se separa de cero. Dos matices: Word2Vec usa una red MLP y las otras dos
regresión logística, así que la comparación mezcla representación y algoritmo;
y en BERT los pesos están congelados, por lo que estos resultados no
representan lo que se obtiene con fine-tuning.

Esta comparación se hace con los embeddings congelados; el fine-tuning se
analiza en la sección 3.2.

Hemos hecho unas veinte comparaciones con un nivel de confianza del 95 % cada una, así
que alguna diferencia puede salir «significativa» por azar. Las más ajustadas
(Word2Vec frente a BERT en el nivel 1, y SciBERT frente a BERT en el nivel 1)
deben interpretarse con cautela.

### 3.2 Fine-tuning frente al resto

| Diferencia de macro-F1 (test) | Nivel 2 [IC 95 %] | Nivel 1 [IC 95 %] |
|---|---|---|
| Fine-tuning SciBERT − TF-IDF | +0,026 [+0,0001, +0,054] | +0,026 [+0,006, +0,047] |
| Fine-tuning BERT − TF-IDF | +0,010 [−0,016, +0,037] (no sig.) | +0,031 [+0,012, +0,053] |
| Fine-tuning SciBERT − fine-tuning BERT | +0,017 [−0,002, +0,035] (no sig.) | −0,006 [−0,023, +0,012] (no sig.) |
| Fine-tuning BERT − BERT congelado | +0,132 [+0,105, +0,154] | +0,107 [+0,087, +0,126] |
| Fine-tuning SciBERT − SciBERT congelado | +0,157 [+0,132, +0,180] | +0,115 [+0,094, +0,134] |

Actualizar los pesos del Transformer mejora de forma muy clara a usarlo como
extractor congelado (entre 11 y 16 puntos). Frente a TF-IDF, el resultado
depende de la granularidad: con 6 clases el fine-tuning lo supera de forma
significativa, pero con 39 clases solo SciBERT lo hace, y por un margen
que apenas excluye el cero (límite inferior +0,0001), por lo que lo tratamos
como indicio y no como una conclusión firme. Entre BERT y SciBERT ajustados
no hay diferencia significativa en ningún nivel. Por tanto, el ranking de
las representaciones **sí cambia** con la granularidad: el modelo ajustado
se separa de TF-IDF en el nivel 1 y queda prácticamente empatado en el
nivel 2.

## 4. Extensión: ¿qué aporta el texto?

Los metadatos de un proyecto (coste, financiación, duración, países) no tienen
relación directa con su resumen. La extensión se pregunta cuánto de lo que
consigue un modelo de texto podría obtenerse **sin leer los resúmenes**. Para
ello comparamos un clasificador que usa solo metadatos con otro que usa solo
el texto.

Como segunda extensión, comparamos los embeddings de un modelo genérico (BERT)
con los de uno especializado en textos científicos (SciBERT) en la sección 4.2.

### 4.1 Clasificador solo con metadatos

**Variables** (`src/metadata.py`):

| Variable | Transformación |
|---|---|
| Coste total y contribución de la UE | Logaritmo (hay valores muy grandes) |
| Duración | Meses entre `startDate` y `endDate` |
| Número de países participantes | Contado en `countryContr` |
| País coordinador | Una columna por cada uno de los 20 países más frecuentes en train, más «otros» |

Como en el resto del proyecto, todo lo que se aprende de los datos (medianas
para rellenar las 11 fechas ausentes, lista de países y escalado) se ajusta
**solo con train**. El resultado son 25 variables por proyecto.

**Modelo:** regresión logística con `class_weight="balanced"`. El valor de
`C` se eligió en validación, aunque apenas influye (macro-F1 entre 0,0153 y
0,0156 para C = 0,1, 1 y 10): no hay mucha señal que aprender.

**Resultados (nivel 2):**

| Modelo | Split | Macro-F1 | IC 95 % | Accuracy |
|---|---|---|---|---|
| Baseline (clase mayoritaria) | test | 0,0050 | [0,0046, 0,0054] | 0,1084 |
| Solo metadatos | val | 0,0156 | | 0,0169 |
| Solo metadatos | test | 0,0168 | [0,0129, 0,0206] | 0,0192 |
| Solo texto (TF-IDF) | test | 0,4178 | [0,3934, 0,4356] | 0,5450 |

**Interpretación.** Los metadatos apenas informan del tema del proyecto: su
macro-F1 supera al baseline, pero queda unos 40 puntos por debajo del texto
(diferencia significativa, IC [0,377, 0,419]). El coste, la duración o el
país coordinador no dicen de qué trata un proyecto, porque proyectos de
cualquier área pueden tener valores parecidos.

Su accuracy (1,9 %) queda incluso por debajo del baseline y del azar (1/39 ≈
2,6 %). No es un error: `class_weight="balanced"` da mucho peso a las clases
pequeñas, así que el modelo casi nunca predice las grandes, que son las que
suben el accuracy. Es una muestra más de que el accuracy engaña con clases
desbalanceadas.

**Limitación.** Solo hemos probado un modelo lineal. Un modelo no lineal
(por ejemplo, un random forest) podría captar combinaciones de variables,
aunque es poco probable que cambie la conclusión dada la distancia con el
texto.

### 4.2 BERT genérico frente a SciBERT

Repetimos el clasificador con los vectores de SciBERT
(`allenai/scibert_scivocab_uncased`, mismas condiciones; mejor C=0,003).

| | Nivel 2 | Nivel 1 |
|---|---|---|
| BERT genérico | 0,2957 | 0,5775 |
| SciBERT | 0,2873 | 0,5644 |
| Diferencia (SciBERT − BERT) [IC 95 %] | −0,008 [−0,023, +0,006] (no significativa) | −0,013 [−0,024, −0,002] |

El modelo especializado en textos científicos **no mejora** al genérico: en
el nivel 2 la diferencia no es significativa y en el nivel 1 es pequeña y
desfavorable. Una explicación posible es que los resúmenes de H2020 combinan
ciencia con temas de negocio, sociedad o política, y que con los pesos
congelados y una simple media de tokens el vocabulario científico de SciBERT
aporta poco. Con fine-tuning tampoco aparece una diferencia significativa
entre ambos (sección 3.2).

### 4.3 Metadatos y texto con un mismo MLP

La sección 4.1 compara un modelo lineal de metadatos con un modelo de texto
distinto (TF-IDF). Para aislar el efecto de la **entrada** repetimos la
comparación con la **misma red** (el MLP de la sección 2.3), los mismos
splits y la misma métrica, cambiando solo lo que recibe
(`src/mlp_extension.py`):

| Variante | Entrada | Columnas |
|---|---|---|
| Solo texto | Word2Vec (GloVe), estandarizado con train | 300 |
| Solo metadatos | Las 25 variables de `src/metadata.py` | 25 |
| Texto + metadatos | Los dos vectores concatenados | 325 |

La fusión es por **concatenación**: se pega el vector de texto con el de
metadatos y un único MLP aprende a pesar ambos grupos de columnas. Los
metadatos no pasan por Word2Vec, porque son magnitudes y categorías y no
palabras. Para que la diferencia se deba a la entrada y no al ajuste, las tres
variantes usan la configuración elegida para el texto (sección 2.3), y el
test se evalúa una sola vez al final.

**Resultados (nivel 2):**

| Modelo (MLP) | Entrada | Val macro-F1 | Test macro-F1 [IC 95 %] | Test accuracy |
|---|---|---|---|---|
| Solo metadatos | 25 | 0,0387 | 0,0351 [0,0304, 0,0398] | 0,0610 |
| Solo texto (Word2Vec) | 300 | 0,3241 | 0,3423 [0,3200, 0,3620] | 0,4360 |
| Texto + metadatos | 325 | 0,3353 | 0,3393 [0,3181, 0,3572] | 0,4410 |

El F1 de cada una de las 39 clases para las tres variantes se genera en
`results/extension_f1_por_clase_nivel2_test.csv`.

Los metadatos alcanzan el 12 % del macro-F1 del texto en validación y el 10 % en test. Se puede concluir que por si solos apenas aportan información para clasificar los proyectos. Si los combinamos al texto la diferencia que se aprecia es mínima.


## 5. Análisis de errores

Analizamos los errores del mejor modelo del proyecto en el nivel 2, SciBERT con
fine-tuning, en test: 1.896 errores sobre 4.798 proyectos (39,5 %;
`notebooks/analisis_errores.ipynb`). Lo elegimos por ser el de mayor macro-F1 tanto
en validación como en test (aunque su ventaja sobre TF-IDF y sobre BERT ajustado no es clara, sección 3.2). Con TF-IDF el mismo análisis daba 2.183 errores (45,5 %)
y unas proporciones muy parecidas, que se muestran en la tabla.

### 5.1 ¿Confusiones razonables o no relacionadas?

| Medida | SciBERT (fine-tuning) | TF-IDF |
|---|---|---|
| Errores entre categorías hermanas (mismo nivel 1) | 34,3 % | 33,9 % |
| Lo esperado si el error fuera al azar | 16,6 % | 16,5 % |
| Errores en que la predicción es otra categoría del proyecto (descartada al construir la etiqueta) | 53,3 % | 57,1 % |

| Tipo de error (SciBERT) | Errores | % |
|---|---|---|
| La predicción es otra área del proyecto | 1.010 | 53,3 % |
| Hermana de la clase real, pero no área del proyecto | 287 | 15,1 % |
| **Ni hermana ni área del proyecto** | **599** | **31,6 %** |

Los errores caen en una categoría hermana el doble de lo esperado por azar, y en
más de la mitad de los casos el modelo predice **otra de las áreas que el proyecto
también tiene**. Solo unos 3 de cada 10 errores son confusiones sin relación
aparente (el 12,5 % del test). Si se aceptara como acierto cualquiera de las
áreas del proyecto, el accuracy pasaría del 60,5 % al 81,5 %.

El fine-tuning reduce el número de errores, pero no cambia su naturaleza: la
proporción de errores entre hermanas es prácticamente la misma que con TF-IDF.

*Por tanto*, buena parte del error no se debe al modelo sino a la
simplificación de la etiqueta (quedarnos con la primera área), lo que
confirma el techo descrito en el enunciado.

### 5.2 Matriz de confusión

Las clases están ordenadas por su categoría de nivel 1; las líneas rojas
separan los grupos de hermanas.

![Matriz de confusión SciBERT con fine-tuning](figures/matriz_confusion_scibert_ft.png)

La diagonal domina con claridad, y buena parte de los errores quedan dentro de
los bloques de hermanas. Hay confusiones entre bloques con sentido temático:
*veterinary sciences* se reparte entre *basic medicine* y *biological sciences*,
*media and communications* se predice sobre todo como *computer and information
sciences*, y *other humanities* como *history and archaeology*.

Cinco clases pequeñas casi nunca se predicen (sus columnas están en blanco):
*other medical sciences*, *agricultural biotechnology*, *environmental
biotechnology*, *media and communications* y *other humanities*. Como el modelo
casi nunca las elige, su F1 es 0 y arrastran el macro-F1.

### 5.3 F1 por clase

Las mejores clases alcanzan un F1 de 0,67–0,71 (*clinical medicine*, *physical
sciences*, *basic medicine*). Las cinco peores tienen F1 = 0 y todas tienen entre 1
y 9 proyectos en test, por lo que su F1 es muy inestable; al pesar igual que las
demás en el macro-F1, lo reducen notablemente.

### 5.4 Ejemplos

Entre los errores sin relación aparente hay casos en que la etiqueta o la
predicción son discutibles. Un proyecto sobre análisis de la diferenciación
neuronal en células individuales, etiquetado como *medical biotechnology*, se
predice como *biological sciences*, lo cual es razonable. Un proyecto de
evaluación del impacto social de tecnologías de helicópteros, etiquetado como
*mechanical engineering*, se predice como *economics and business*, porque su
resumen habla sobre todo de societal benefits. Otros son errores genuinos
del modelo: un proyecto de terapia celular para el ictus, etiquetado como *medical
biotechnology*, se predice como *economics and business*. Son casos aislados, pero
coherentes con la advertencia del enunciado sobre cómo se generaron las etiquetas.

### 5.5 Matriz de confusión del MLP (Word2Vec)

Con (`src/plot_confusion.py`) se obtiene la matriz de confusión para la clasificación del MLP usando como entrada los vectores de Word2Vec.

![Matriz de confusión del MLP sobre Word2Vec](figures/confusion_w2v_glove300_mlp_nivel2_test.png)

| Medida (test, nivel 2) | TF-IDF | MLP (Word2Vec) |
|---|---|---|
| Errores entre categorías hermanas (mismo nivel 1) | 33,9 % | 35,5 % |
| Lo esperado si el error fuera al azar | 16,5 % | 16,4 % |

Los errores del MLP son de tipo parecido a los de TF-IDF: el 35,5 % cae en una
categoría hermana, más del doble de lo esperado por azar (16,4 %), frente al
33,9 % de TF-IDF (esperado 16,5 %).

Las diez confusiones más frecuentes en test (nivel 2):

| Clase real | Clase predicha | Proyectos | % de la clase real | ¿Hermanas? |
|---|---|---|---|---|
| *biological sciences* | *basic medicine* | 47 | 9 % | No |
| *computer and information sciences* | *electrical engineering, electronic engineering, information engineering* | 37 | 8 % | No |
| *biological sciences* | *medical biotechnology* | 35 | 7 % | No |
| *basic medicine* | *clinical medicine* | 34 | 12 % | Sí |
| *clinical medicine* | *basic medicine* | 33 | 12 % | Sí |
| *physical sciences* | *nanotechnology* | 29 | 7 % | No |
| *basic medicine* | *medical biotechnology* | 29 | 10 % | Sí |
| *biological sciences* | *clinical medicine* | 29 | 6 % | No |
| *biological sciences* | *agriculture, forestry, and fisheries* | 28 | 5 % | No |
| *basic medicine* | *health sciences* | 28 | 10 % | Sí |

Ninguna confusión domina: la mayor es el 12 % de su clase real y las diez
suman 329 de los 2.706 errores (≈ 12 %), así que el error está repartido entre
muchas parejas de clases. Las más frecuentes son entre áreas próximas
temáticamente. La frontera entre ciencias de la vida y medicina concentra
buena parte: *basic medicine* interviene en 5 de las 10 y *biological sciences*
es la clase real en 4 de ellas (se predice como *basic medicine*, *medical
biotechnology*, *clinical medicine* y *agriculture, forestry, and fisheries*).
Seis de las diez cruzan de grupo, pero con sentido temático (por ejemplo,
*computer and information sciences* como *electrical engineering…* o
*physical sciences* como *nanotechnology*), y las cuatro restantes son entre
hermanas del grupo de medicina.

*Por tanto*, los errores del MLP no son aleatorios: se concentran en áreas
vecinas, igual que en TF-IDF.

## 6. Conclusiones y limitaciones

**Conclusiones.**

- **Entre los modelos sin fine-tuning, TF-IDF es el mejor** (0,418 frente a 0,342
  de Word2Vec + MLP y 0,296 de BERT congelado), y no necesita GPU. Word2Vec ocupa
  un lugar intermedio: supera a BERT congelado, pero no a TF-IDF. En el MLP,
  ajustar hiperparámetros apenas ayudó (+0,013 en validación) y más capas no mejoraron.

- **El fine-tuning es lo que más mejora el resultado.** Ajustar los pesos de BERT o
  SciBERT sube el macro-F1 entre 11 y 16 puntos respecto a usar los mismos modelos
  como extractores congelados (sección 3.2).
- **Frente a TF-IDF, el resultado depende de la granularidad.** Con 6 clases el
  fine-tuning supera de forma significativa a TF-IDF (+0,03). Con 39 clases solo
  SciBERT lo supera, y por un margen que apenas excluye el cero, así que lo tomamos
  como indicio y no como conclusión firme. Un modelo mucho más sencillo (TF-IDF +
  regresión logística) queda a la par del Transformer en el nivel más fino.
- **SciBERT no aporta una ventaja demostrable sobre BERT genérico**, ni congelado
  ni con fine-tuning: las diferencias no son significativas (secciones 3.2 y 4.2).
- **El texto es la fuente de información.** Los metadatos por sí solos apenas superan
  al azar (sección 4) y no mejoran cuando se añaden al texto, ni con regresión logística (4.1) ni con un MLP (4.3).
- **Los errores no son aleatorios**: se concentran en áreas vecinas del mismo nivel 1
  y, a menudo, en otra de las áreas que el propio proyecto tiene asignadas
  (sección 5).

**Limitaciones.**

- **Etiqueta ruidosa.** Cada proyecto tiene varios códigos EuroSciVoc y usamos solo
  el primero válido, por lo que parte de los «errores» son clasificaciones
  razonables de otra área del mismo proyecto.
- **Desbalanceo y clases pequeñas.** Con 39 clases, el macro-F1 es muy sensible a
  las clases con pocos proyectos en test.
- **Truncamiento a 512 tokens** en BERT y SciBERT; los pocos resúmenes más largos
  pierden su final.
- **Una sola semilla y una sola partición.** Los intervalos de confianza recogen la
  variabilidad del test, pero no la del entrenamiento (en fine-tuning puede ser
  de varios puntos).
- **Hiperparámetros de fine-tuning no optimizados.** Se usaron los mismos para los
  cuatro modelos, sin búsqueda en validación.
- **Representación y algoritmo mezclados.** Word2Vec usa un MLP y el resto regresión
  logística (sección 3.1).
- **Comparaciones múltiples.** Unas veinte comparaciones al 95 %: alguna diferencia
  puede salir significativa por azar.

## Cómo reproducir

1. Colocar `projects.xlsx` en `data/` (no se incluye en el repositorio).
2. Instalar las dependencias y el modelo de SpaCy:

   ```
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. Los notebooks están pensados para Google Colab: subir a la sesión los
   ficheros de `data/` y `src/` que indica la primera celda de cada uno.
4. El notebook `3_bert_sklearn.ipynb` necesita además los ficheros de
   embeddings (`emb_*.npy` y `emb_*_ids.npy`); hay que subirlos a la sesión de
   Colab junto con los de `data/`.

5. **Word2Vec + MLP y extensión** (se ejecutan en local, no necesitan GPU; el
   primer paso descarga GloVe y necesita conexión). Desde `src/`:

   ```
   python w2v_features.py              # calcula y guarda la matriz de 300 dimensiones
   python mlp_w2v.py --nivel 2         # búsqueda, entrenamiento y evaluación en val y test
   python mlp_w2v.py --nivel 1         # reutiliza la mejor configuración del nivel 2
   python plot_curves_mlp.py           # curvas de aprendizaje (figures/)
   python plot_confusion.py --nivel 2  # matriz de confusión en test (figures/)
   python mlp_extension.py --nivel 2   # solo metadatos y texto + metadatos
   ```

   El nivel 2 no repite la búsqueda si ya existe `results/mlp_w2v_best_cfg.json`:
   hay que borrarlo si cambian los splits, las etiquetas o el espacio de
   búsqueda. Estos pasos necesitan además `torch`, `gensim` y `matplotlib`
   (en `requirements.txt`).

6. **Fine-tuning** (Colab con GPU T4, aprox. 1 h por modelo y nivel). Entrena
   `bert-base-uncased` y `allenai/scibert_scivocab_uncased` con los
   hiperparámetros de la sección 2.4 y guarda las predicciones de test.

7. **Intervalos y comparaciones** (`notebooks/4_comparaciones.ipynb`, en Colab).
   Subir a la sesión `eval.py`, `config.py`, `significance.py`, la carpeta
   `results/` y los cuatro CSV de predicciones del fine-tuning. El notebook los
   convierte al formato común, calcula los intervalos del 95 % de todos los
   modelos y las comparaciones por bootstrap pareado de las secciones 3.1 y 3.2.

## Referencias

- Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding.*
- Beltagy, Lo y Cohan (2019). *SciBERT: A Pretrained Language Model for Scientific
  Text.*
- Pennington, Socher y Manning (2014). *GloVe: Global Vectors for Word
  Representation.*
- spaCy (Explosion), modelo `en_core_web_sm`.
- Wolf et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.*

