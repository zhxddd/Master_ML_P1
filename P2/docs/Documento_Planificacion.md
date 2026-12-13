# Planteamiento, decisiones de diseño y avances

Práctica 2 de Machine Learning: Predicción de la demanda eléctrica diaria a 7 días.

Grupo: Mario Carpena Moreno, Zhuxun Dong

Este documento detalla cómo ha evolucionado el planteamiento, qué se ha ido decidiendo y por qué.

**Última revisión: 13 de diciembre.**

## Organización del trabajo

Un notebook por cada paso del proyecto y el código reutilizable en `src/`, igual que en la práctica 1.

| # | Notebook | Responsable | Contenido | Produce |
|---|---|---|---|---|
| 0 | `0_EDA.ipynb` | Mario, Zhuxun | Integridad temporal, faltantes, descripción de la serie objetivo, descomposición, autocorrelación, estacionariedad y variables auxiliares | Lista de problemas detectados |
| 1 | `1_PRE.ipynb` | Mario, con correcciones de Zhuxun | Eliminación de columnas, imputación, agrupación diaria y partición temporal | `data/ree_diario.csv`, `data/split.json` |
| 2 | `2_FEAT.ipynb` | Zhuxun | Selección de retardos, calendario, covariables y transformaciones | `LAGS` y `EXOG_COLS` en `src/config.py`, `results/2_FEAT_validacion.csv` |
| 3 | `3_Modelos.ipynb` | Mario, Zhuxun | Ajuste de hiperparámetros, comparación en validación, evaluación en test y modelo final | `results/3_Modelos_validacion.csv`, `results/3_Modelos_test.csv` |
| 4 | `4_TestEstadistico.ipynb` | Zhuxun | Test de Diebold-Mariano entre el modelo elegido y el resto (apartado opcional) | `results/4_Estadistica_dm_global.csv` |

```
src/
├── config.py      # semilla, rutas, horizonte, tamaños de partición, festivos y variables seleccionadas
├── data.py        # carga de datos, partición guardada y validación cruzada
├── features.py    # variables de calendario
└── evaluation.py  # métricas, backtesting y error por paso del horizonte
```

## Avances

| Fecha | Avance |
|---|---|
| 27 nov | Estructura de la P2 dentro del repositorio de la P1, con su propio entorno |
| 28-29 nov | Esqueleto del EDA y primera versión casi completa |
| 1-3 dic | Preprocesamiento: primera versión, partición y correcciones. Se crean `config.py` y `data.py` |
| 4 dic | Selección de variables y estructura del notebook de modelado |
| 6 dic | Primera versión de los modelos, corrección, ajuste y primera evaluación en test |
| 8 dic | Test ADF en el EDA y primera versión del test de Diebold-Mariano |
| 10 dic | Test KPSS en el EDA |
| 11 dic | SVR con estrategia recursiva, nueva rejilla de LightGBM y actualización del contraste estadístico. Comienza la redacción de la memoria |
| 12 dic | Revisión de la memoria y limpieza de los notebooks |

## Registro de decisiones

| Fecha | Decisión | Motivo |
|---|---|---|
| 29 nov | El EDAdescriptivo, no fija retardos, variables ni transformaciones | Utiliza la serie completa, incluido el test. Esas decisiones se toman después, solo con entrenamiento y validación |
| 1 dic | Imputar `demanda_real` a nivel horario, antes de agrupar por días | Si se agrupa primero, la media de los 6 días afectados se calcula con solo 7 horas, en su mayoría nocturnas |
| 2 dic | Test con las últimas 26 semanas, en lugar de 52 | Con tres años de datos, un año completo de test dejaría muy poco histórico para entrenar. Las fechas de las dos opciones se guardan en `split.json` |
| 2 dic | Validación de 52 semanas con ventana expansiva | La elección de variables e hiperparámetros deben realizarse con un año completo, para cubrir todas las épocas |
| 3 dic | Marcar los días imputados y excluirlos de las métricas | Su valor es una estimación, no una medida real |
| 4 dic | Naive estacional como única referencia | El último valor observado antes de cada fold es un domingo, por lo que repetir el día anterior sería demasiado fácil de batir |
| 4 dic | Un único conjunto de variables para todos los modelos | Seleccionar variables para cada modelo es mucho más costoso |
| 4 dic | 14 retardos | Es la única ventana que mejora claramente al naive, y la PACF es significativa hasta unas dos semanas |
| 4 dic | Descartar `festivo_lag7`, propuesta el 1 de diciembre | Se había planteado para avisar de que el retardo 7 procede de un festivo, pero empeora el MAE (de 998 a 1005 MW) |
| 4 dic | Sin covariables de generación ni precio | Ninguna combinación mejora el modelo univariante, que además no depende de que esos datos estén disponibles |
| 4 dic | Sin transformar la serie | La raíz cuadrada, la diferenciación y las medias móviles empeoran el error |
| 4 dic | Ridge, SVR y LightGBM | Ver *Modelos* |
| 6 dic | Fijar el kernel RBF en SVR | El caso lineal ya está cubierto por Ridge |
| 6 dic | En test, un solo entrenamiento y origen avanzando de día en día | Es el esquema estándar |
| 8 dic | Test de Diebold-Mariano en lugar de Wilcoxon | Las predicciones consecutivas se solapan y sus errores están autocorrelacionados. Wilcoxon supone que son independientes |
| 10 dic | Añadir KPSS como complemento del ADF | El ADF solo contrasta la raíz unitaria. KPSS indica que la serie es compatible con una estacionaria en torno a una tendencia, lo que respalda no diferenciar |
| 10 dic | Mantener `dia_festivo` junto a `no_laborable` | Parece redundante, pero al quitarla el MAE y RMSE aumentan ligeramente|
| 11 dic | Probar la estrategia recursiva con SVR | Hasta entonces solo se había utilizado la directa. Se limita al mejor regresor por coste |
| 11 dic | Centrar la rejilla de LightGBM en 300 árboles | En las dos búsquedas anteriores el óptimo quedaba en el borde de la rejilla |