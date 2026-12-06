# Proyecto-de-datos
Proyecto de la asignatura de Tratamiento de Datos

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
aunque la medición en tokens para los modelos contextuales se hará con el
tokenizador de cada modelo. Hay algún resumen extremadamente corto, con menos de 20 palabras.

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
cuatro mejores configuraciones (0,376–0,386) son pequeñas y se evaluarán con
bootstrap antes de sacar conclusiones.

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
| **TF-IDF + regresión logística** | **0,4178 [0,3934, 0,4356]** | **0,6530 [0,6328, 0,6711]** |
| Word2Vec (GloVe) + MLP | 0,3423 [0,3200, 0,3620] | 0,5938 [0,5758, 0,6109] |
| BERT genérico (congelado) + regresión logística | 0,2957 [0,2799, 0,3094] | 0,5775 [0,5601, 0,5932] |
| SciBERT (congelado) + regresión logística | 0,2873 [0,2714, 0,2999] | 0,5644 [0,5476, 0,5800] |

*Word2Vec (GloVe de 300 dimensiones) + MLP se describe en la sección correspondiente de este informe.*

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

Hemos hecho varias comparaciones con un nivel de confianza del 95 % cada una, así
que alguna diferencia puede salir «significativa» por azar. Las más ajustadas
(Word2Vec frente a BERT en el nivel 1, y SciBERT frente a BERT en el nivel 1)
deben interpretarse con cautela.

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
aporta poco. Con fine-tuning el resultado podría ser distinto.

## 5. Análisis de errores

Analizamos los errores del modelo TF-IDF + regresión logística en test
(nivel 2): 2.183 errores sobre 4.798 proyectos (`notebooks/analisis_errores.ipynb`).
Se repetirá con el mejor modelo del proyecto cuando estén todos los resultados.

### 5.1 ¿Confusiones razonables o no relacionadas?

| Medida | Valor |
|---|---|
| Errores entre categorías hermanas (mismo nivel 1) | 33,9 % |
| Lo esperado si el error fuera al azar | 16,5 % |
| Errores en que la predicción es otra categoría del proyecto (descartada al construir la etiqueta) | 57,1 % |

| Tipo de error | Errores | % |
|---|---|---|
| La predicción es otra área del proyecto | 1.246 | 57,1 % |
| Hermana de la clase real, pero no área del proyecto | 296 | 13,6 % |
| **Ni hermana ni área del proyecto** | **641** | **29,4 %** |

Los errores caen en una categoría hermana el doble de lo esperado por azar, y
en más de la mitad de los casos el modelo predice **otra de las áreas que el
proyecto también tiene**. Solo unos 3 de cada 10 errores son confusiones sin
relación aparente (el 13,4 % del test). Si se aceptara como acierto cualquiera
de las áreas del proyecto, el accuracy pasaría del 54,5 % al 80,5 %.

*Por tanto*, buena parte del error no se debe al modelo sino a la
simplificación de la etiqueta (quedarnos con la primera área), lo que
confirma el techo descrito en el enunciado.

### 5.2 Matriz de confusión

Las clases están ordenadas por su categoría de nivel 1; las líneas rojas
separan los grupos de hermanas.

![Matriz de confusión TF-IDF](figures/matriz_confusion_tfidf.png)

La diagonal domina y muchos errores quedan dentro de los bloques de hermanas
(por ejemplo, entre las clases de humanidades). Algunas clases grandes
(*computer and information sciences*, *biological sciences*, *environmental
engineering*) atraen errores de muchas otras. Hay confusiones entre bloques con
sentido temático: *veterinary sciences* se predice casi siempre como
*biological sciences*, y *media and communications* como *computer and
information sciences*.

### 5.3 F1 por clase

Las mejores clases alcanzan un F1 de 0,61–0,62 (*clinical medicine*,
*physical sciences*, *medical biotechnology*). Las cinco peores tienen F1 = 0 y
todas tienen entre 1 y 6 proyectos en test, por lo que su F1 es muy inestable;
al pesar igual que las demás en el macro-F1, lo reducen notablemente.

### 5.4 Ejemplos

En algunos errores sin relación aparente, la predicción parece más razonable
que la etiqueta: un proyecto de software para renovación de edificios
etiquetado como *political sciences* se predice como *computer and
information sciences*, y un sistema de propulsión marina etiquetado como
*economics and business* se predice como *physical sciences*. Son casos
aislados, pero coherentes con la advertencia del enunciado sobre cómo se
generaron las etiquetas.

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