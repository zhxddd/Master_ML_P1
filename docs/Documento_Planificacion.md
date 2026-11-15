# Planteamiento, decisiones de diseño y avances

Práctica 1 de Machine Learning: Predicción multiclase del riesgo cardiovascular (Bajo, Moderado, Alto).

Grupo: Mario Carpena Moreno · Zhuxun Dong

Este documento detalla cómo ha evolucionado el planteamiento, qué se ha ido decidiendo y por qué. Se actualiza cada vez que cambia una decisión.

**Última revisión: 15 de noviembre.**

## Organización del trabajo

Un notebook por cada paso del proyecto y el código reutilizable en `src/`. Cada notebook es administrado por un miembro, para evitar así conflictos de merge en los `.ipynb`.

| # | Notebook | Dueño | Contenido | Produce |
|---|---|---|---|---|
| 0 | `0_EDA.ipynb` | Zhuxun | Calidad del dataset (faltantes, valores imposibles, atípicos, desbalanceo), distribuciones, correlaciones y relación de cada variable con el riesgo | Lista de problemas detectados |
| 1 | `1_PRE.ipynb` | Mario | Presenta y justifica cada técnica de preprocesamiento, con el antes y el después. Define las recetas que se evalúan | `src/preprocessing.py` |
| 2 | `2_Validacion.ipynb` | Zhuxun | Partición estratificada en train y test, esquema de validación y métricas | `src/evaluation.py`, `data/split.json` |
| 3 | `3_Base_models.ipynb` | Mario | Regresión Logística, Árbol de decisión y SVC con todas las recetas | `results/base_models.csv` |
| 4 | `4_Ensambles.ipynb` | Zhuxun | Random Forest, Extra Trees, AdaBoost, LightGBM y Stacking con todas las recetas | `results/ensambles.csv` |
| 5 | `5_Comparativa.ipynb` | Zhuxun | Comparativa modelo × receta, matrices de confusión y evaluación final en test. Lee `results/` sin reentrenar | Tablas y figuras de la memoria |
| 6 | `6_Tests_estadisticos.ipynb` | Zhuxun | Comparación estadística entre modelos (apartado opcional). Lee `results/` sin reentrenar | — |

```
src/
├── config.py         # semilla, rutas, listas de columnas, rangos plausibles, número de folds
├── data.py           # carga de datos y partición train/test guardada
├── preprocessing.py  # piezas del preprocesamiento y recetas (PREPROCESSINGS)
├── models.py         # modelos y sus grids de hiperparámetros
└── evaluation.py     # build_pipeline(), run_experiment(), fit_final()
```

## Registro de decisiones

| Fecha | Decisión | Motivo |
|---|---|---|
| 8 nov | Imputación simple en lugar de multivariante | Las variables casi no están correlacionadas (\|ρ\| ≤ 0.11): ningún imputador mejora a una constante |
| 8 nov | No se imputa el LDL con la fórmula de Friedewald | Los lípidos no son coherentes entre sí: HDL + LDL supera el colesterol total en el 25 % de los pacientes |
| 9–10 nov | La receta de preprocesamiento deja de ser un hiperparámetro: se evalúa cada pareja (modelo, receta) por separado | El enunciado pide evaluar todas las combinaciones de modelos y técnicas, así cada receta aparece en la tabla de resultados |
| 9–10 nov | Pipeline plano de imblearn en lugar de uno anidado | scikit-learn rechaza los samplers como paso intermedio e imblearn rechaza los Pipelines anidados |
| 9–10 nov | F1 macro como criterio de selección y recall de Alto como métrica clínica | El recall de Alto por sí solo se maximiza prediciendo siempre Alto |
| 9–10 nov | El balanceo es un factor de la receta: sin balancear, `class_weight` o SMOTE-NC | Su efecto queda a la vista en vez de escondido en el ajuste de hiperparámetros |
| 10 nov | Se descarta la CV anidada: CV plana de 10 folds + hold-out | Sesgo medido de +0.013 como máximo, frente a un ruido entre folds de 0.04 y un coste 4.5 veces mayor |
| 10 nov | Raíz cuadrada en triglicéridos y `log1p` en las otras cuatro variables asimétricas | El logaritmo deja los triglicéridos con asimetría −1.05 y la raíz, con 0.20. Yeo-Johnson no hace falta |
| 11 nov | Panel de modelos: 3 base y 4 ensambles | Ver *Modelos* |
| 11 nov | Un solo notebook para bagging y boosting | Comparten estructura y fichero de resultados |
| 15 nov | Las recetas imputan con la media en lugar de la mediana | En la prueba de imputadores las dos son equivalentes (0.825 frente a 0.826) |
| 15 nov | Stacking entra como quinto ensamble | Combina los mejores modelos de cada familia |
| 15 nov | LightGBM usa el mismo grid que AdaBoost | Comparación directa entre los dos algoritmos de boosting |
| 15 nov | Tests estadísticos: t-test corregido de Nadeau y Bengio con corrección de Holm | Corrige la dependencia entre folds. Friedman + Nemenyi están pensados para varios datasets (Demšar, 2006) |

## Conclusiones del EDA

- **Faltantes:** 4 variables, entre un 5 y un 8 % cada una, donde el 23.6 % de los pacientes tiene al menos uno. Faltan al azar (chi-cuadrado con p > 0.05) y casi nunca coinciden en el mismo paciente. → Imputar, sin columna indicadora.
- **Imputadores:** al enmascarar valores conocidos, el error absoluto medio en datos estandarizados es 0.909 con KNN, 0.848 con Random Forest iterativo, 0.826 con la mediana y 0.825 con la media. Una constante da alrededor de 0.80.
- **Valores imposibles:** 177 alcoholes negativos, 41 valores de ejercicio por encima de 7 días, 20 HDL por debajo de 10 y casos sueltos en otras variables. No son errores al azar, es decir, conservan la dirección del dato real (el 82 % de los alcoholes negativos es de riesgo bajo, frente al 50 % del dataset). → Se recortan al límite plausible, donde recortar o pasar a NaN cambia el F1 macro en 0.01 como mucho.
- **Incoherencias entre columnas:** HDL + LDL supera el colesterol total en el 25 % de los pacientes, la fórmula de Friedewald no se cumple y hay 44 casos con diastólica ≥ sistólica. → Indican datos sintéticos, es decir, es una limitación del estudio.
- **Atípicos:** se concentran en las 5 variables asimétricas (colesterol total, ácido úrico, presión sistólica, triglicéridos y PCR), casi todos en la cola superior. No son errores. → No se eliminan, sino que se transforman.
- **Clase objetivo:** 50 / 30 / 20 %. Un modelo que diga siempre "Bajo" acierta el 50 %. → La accuracy no sirve como métrica principal.
- **Correlaciones:** entre variables, |ρ| ≤ 0.11, incluso en pares clínicamente relacionados. Con el riesgo, como máximo ρ = 0.39 (alcohol). → Muchas señales débiles, por tanto, no se descarta ninguna variable.
- **Categóricas:** sin problemas de calidad. En `nivel_actividad` el riesgo alto baja del 31 % (Sedentario) al 8 % (Muy activo). → Codificación ordinal.

## Preprocesamiento

Todo el preprocesamiento va dentro de un único Pipeline plano de imblearn, que se ajusta solo con los datos de entrenamiento de cada fold:

```
pre → impute → balance → post → clean → clf
```

- **`pre`:** recorte de valores imposibles, transformación de las variables asimétricas y `StandardScaler` en las numéricas. Las categóricas se codifican como ordinales (`nivel_actividad` con su orden real) y las binarias pasan tal cual.
- **`impute`:** imputación con todas las columnas ya en números.
- **`balance`:** nada, `class_weight="balanced"` en el modelo, o SMOTE-NC. Las nominales, la ordinal y las binarias se declaran como categóricas para que SMOTE-NC no las interpole.
- **`post`:** one-hot de las nominales. Va después del balanceo porque SMOTE-NC necesita cada categórica en una sola columna.
- **`clean`:** limpieza con NCR, solo en una receta.

Cada receta cambia una sola cosa respecto a `base`, para ver qué aporta cada técnica:

| Receta | Diferencia con `base` |
|---|---|
| `base` | Recorte, transformación, escalado e imputación con la media |
| `sin_transformar` | Sin transformar las variables asimétricas |
| `knn` | Imputación con `KNNImputer` |
| `cw` | `class_weight="balanced"`. No aplicable a AdaBoost, que no tiene ese parámetro |
| `smote_nc` | Sobremuestreo con SMOTE-NC |
| `smote_ncr` | SMOTE-NC y limpieza con NCR |

## Modelos

El enunciado pide como mínimo 2 modelos base y 3 ensambles y el panel tiene 3 y 5.

| Tipo | Modelo | Por qué |
|---|---|---|
| Base | Regresión Logística | Referencia lineal e interpretable | 
| Base | Árbol de decisión | Interpretable y pieza base de los ensambles: permite medir cuánto aporta cada uno | 
| Base | SVC | Frontera no lineal sin árboles | 
| Bagging | Random Forest | Ensamble de referencia. Da importancia de variables | 
| Bagging | Extra Trees | Solo cambia el corte aleatorio respecto a Random Forest: la diferencia mide si optimizar los umbrales ayuda o ajusta ruido | 
| Boosting | AdaBoost | Boosting clásico | 
| Boosting | LightGBM | Gradient boosting eficiente, con `class_weight` |
| Stacking | Stacking | LogReg, Random Forest, AdaBoost, LightGBM y SVM, con una Regresión Logística como metamodelo. Los componentes llevan sus hiperparámetros ganadores en la receta `base`, solo se ajusta la `C` del metamodelo |

**Descartados:** KNN y Naive Bayes (sin `class_weight`), MLP (pocos datos, nada interpretable), XGBoost (en multiclase necesita `sample_weight` en el `fit`), HistGradientBoosting y CatBoost.

## Esquema de validación

1. Partición estratificada en train (1803) y test (451), creada una sola vez y guardada en `data/split.json`.
2. Sobre train, un `GridSearchCV` con 10 folds estratificados por cada pareja (modelo, receta), que ajusta solo los hiperparámetros del modelo.
3. Los folds son los mismos para todas las parejas, así que las puntuaciones están emparejadas. Es lo que necesitan los tests estadísticos.
4. Se elige la pareja con mejor F1 macro en CV y se mide en test.

**Métricas:**

| Métrica | Papel |
|---|---|
| F1 macro | Criterio de selección: elige los hiperparámetros y la pareja ganadora |
| Recall de la clase Alto | Métrica clínica crítica. Se informa siempre, pero no se usa sola para elegir |
| Balanced accuracy | Complementaria |

**Limitación: el sesgo de selección.** Los mismos folds eligen la configuración y la puntúan, así que la puntuación de CV es algo optimista. La estimación honesta es la del test. Medido sobre train, en F1 macro, antes de descartar la CV anidada:

HistGradientBoosting se usó solo para esta comprobación y no está en el panel final.

**Ruido:** Cada fold tiene 36 pacientes de clase Alto, así que un paciente son 2.8 puntos de recall. La desviación entre folds ronda 0.04 en F1 macro y 0.07 en recall de Alto, más que la diferencia entre la mayoría de las recetas.

**Reglas contra la fuga de información:**

- La clase nunca entra en ninguna transformación de `X`.
- El remuestreo solo se aplica dentro del Pipeline, nunca antes de dividir los datos.
- Todos los notebooks leen la misma partición guardada. Ninguno hace su propio `train_test_split`.
- El test solo se usa al final, con las parejas ya elegidas.

## Resultados

Ejecución del 15 de noviembre. CV de 10 folds sobre train:

| Pareja | F1 macro | Balanced accuracy | Recall de Alto |
|---|---|---|---|
| Stacking × `cw` | 0.667 ± 0.026 | 0.682 ± 0.025 | 0.798 ± 0.058 |
| LightGBM × `smote_nc` | 0.660 ± 0.037 | 0.668 ± 0.036 | 0.748 ± 0.056 |
| AdaBoost × `smote_nc` | 0.659 ± 0.030 | 0.657 ± 0.033 | 0.645 ± 0.066 |
| LogReg × `knn` (mejor modelo base) | 0.656 ± 0.042 | 0.655 ± 0.040 | 0.673 ± 0.066 |

- **Test** (F1 macro): Stacking × `cw` 0.692, LogReg × `knn` 0.688 y LightGBM × `smote_nc` 0.662.
- **Tests estadísticos:** Stacking × `cw` solo es significativamente mejor que el Árbol de decisión, frente a los otros seis modelos no hay evidencia suficiente.
- El mejor modelo base queda a 0.011 del mejor ensamble en CV y a 0.004 en test: el techo parece ponerlo el ruido de los datos, no el modelo.


