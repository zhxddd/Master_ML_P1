# ML Práctica 2: Demanda eléctrica

**Grupo**

- Mario Carpena Moreno
- Zhuxun Dong

## Entorno

Para la práctica 2 utilizamos un entorno virtual propio con Python 3.12 y las versiones de las librerías indicadas en [requirements.txt](requirements.txt), siguiendo el tutorial facilitado por el profesorado.

Desde la raíz del repositorio, accede a la carpeta `P2/` con `cd P2`. En Windows, ejecuta los siguientes comandos en PowerShell.

```powershell
py -3.12 -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloquea la activación, puedes omitir ese paso y sustituir `python` por `.\env\Scripts\python.exe` en los comandos siguientes.

En macOS y Linux, crea el entorno con `python3.12 -m venv env`, actívalo con `source env/bin/activate` y ejecuta los dos comandos de instalación con `pip`. En macOS, si LightGBM requiere OpenMP, puedes instalarlo con `brew install libomp`.

### Con Conda

También puedes crear el entorno con Conda desde la carpeta `P2/`.

```bash
conda create -n ml-p2 python=3.12 -y
conda activate ml-p2
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Comprobación del entorno

El siguiente comando debe mostrar `1.7.2 0.18.0 4.6.0`.

```bash
python -c "import sklearn, skforecast, lightgbm; print(sklearn.__version__, skforecast.__version__, lightgbm.__version__)"
```

## Datos

Los datos de Red Eléctrica de España (REE) facilitados para la práctica abarcan desde el 1 de enero de 2021 hasta el 31 de diciembre de 2023. En la carpeta `data/` se encuentran los dos ficheros originales.

- [ree_horario.csv](data/ree_horario.csv) contiene 26.280 registros horarios con las variables `fecha_hora`, `demanda_prevista`, `demanda_programada`, `demanda_real`, `precio_spot` y `pvpc`.
- [ree_generacion_diaria.csv](data/ree_generacion_diaria.csv) recoge la generación diaria de energía por tecnología (`gen_*`) durante los 1.095 días del estudio.

## Descripción del proyecto

El objetivo de esta práctica es predecir la demanda eléctrica media de cada uno de los siete días siguientes a partir de la información disponible al finalizar el día actual. Para ello, calculamos la media diaria de la variable `demanda_real`, expresada en MW, y estudiamos qué información aportan la demanda de los días anteriores, el calendario, los precios y la generación eléctrica.

Tras el análisis exploratorio y el preprocesamiento de los datos, seleccionamos las variables y ajustamos los hiperparámetros de tres modelos de regresión con skforecast (Ridge, SVR y LightGBM). Comparamos sus resultados con los de un *naive* estacional, que repite la demanda del mismo día de la semana anterior. En el caso de SVR, estudiamos tanto la estrategia directa como la recursiva.

Reservamos 52 semanas para la validación y las últimas 26 semanas de 2023 para el test. Por último, evaluamos los modelos en el conjunto de test y analizamos si las diferencias observadas son estadísticamente significativas. En la [memoria de la práctica](docs/ML_P2_memoria.pdf) se detallan los resultados, las limitaciones y las posibles mejoras.

## Estructura

La carpeta `P2/` contiene los siguientes directorios, junto con el `README.md` y el fichero de dependencias `requirements.txt`.

- `data/` contiene los datos originales, la serie diaria procesada y las fechas de inicio de validación y test.
- `docs/` recoge la documentación de la práctica y la planificación del trabajo.
- `notebooks/` contiene un notebook por cada fase del proyecto, con su correspondiente análisis.
- `results/` contiene los ficheros CSV con los resultados de validación, test y análisis estadístico.
- `src/` reúne los módulos de Python que comparten los notebooks para configurar los experimentos, cargar los datos, generar las variables de calendario y evaluar los modelos.

```text
P2/
├── data/
│   ├── ree_horario.csv
│   ├── ree_generacion_diaria.csv
│   ├── ree_diario.csv
│   └── split.json
├── docs/
│   ├── Documento_Planificacion.md
│   ├── ML_P2_memoria.pdf
│   ├── Registro_Prompts_P2.md
│   ├── Registro_Prompts_P2.docx
│   ├── Practica_2_Machine_Learning_Demanda_Eléctrica.pdf
│   ├── Práctica 2 de Machine Learning.pptx
│   ├── main.tex
│   └── figures/
├── notebooks/
│   ├── 0_EDA.ipynb
│   ├── 1_PRE.ipynb
│   ├── 2_FEAT.ipynb
│   ├── 3_Modelos.ipynb
│   └── 4_TestEstadistico.ipynb
├── results/
│   ├── 2_FEAT_validacion.csv
│   ├── 3_Modelos_validacion.csv
│   ├── 3_Modelos_test.csv
│   └── 4_Estadistica_dm_global.csv
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   └── features.py
├── README.md
└── requirements.txt
```

## Instrucciones para reproducirlo

Una vez preparado el entorno, ejecuta `python -m jupyterlab` desde `P2/` y abre la carpeta `notebooks/`. Si utilizas VS Code o PyCharm, selecciona el entorno de la práctica como kernel. El directorio de trabajo de cada notebook debe ser `P2/notebooks/` para que las rutas relativas funcionen correctamente.

Ejecuta las celdas de cada notebook de principio a fin, siguiendo este orden.

1. [0_EDA](notebooks/0_EDA.ipynb) analiza la calidad de los datos, la estacionalidad de la demanda y su relación con el resto de las variables.
2. [1_PRE](notebooks/1_PRE.ipynb) trata los valores faltantes, agrupa los datos horarios por días y genera `ree_diario.csv` y `split.json`.
3. [2_FEAT](notebooks/2_FEAT.ipynb) compara las distintas combinaciones de variables y comprueba que la selección coincide con la definida en `src/config.py`.
4. [3_Modelos](notebooks/3_Modelos.ipynb) ajusta los hiperparámetros, compara los modelos en validación y los evalúa en test. La validación semanal permite seleccionar el modelo y la diaria permite analizar el error de cada paso del horizonte. Finalmente, reentrena el modelo elegido con los tres años de datos y predice la primera semana de 2024.
5. [4_TestEstadistico](notebooks/4_TestEstadistico.ipynb) reproduce la evaluación en test y aplica el contraste de Diebold-Mariano con la corrección de Holm.

La ejecución completa sobrescribe los datos procesados y los CSV de resultados. Si solo se quiere comprobar la evaluación en test, se puede ejecutar directamente el último notebook con los ficheros incluidos en el repositorio. Este reconstruye los modelos con los hiperparámetros seleccionados y compara las métricas con [3_Modelos_test.csv](results/3_Modelos_test.csv), evitando repetir las búsquedas de `3_Modelos`.

## Planificación

En el [documento de planificación](docs/Documento_Planificacion.md) se recogen la evolución del planteamiento del problema, el reparto de tareas, las decisiones de diseño y los avances realizados a lo largo de la práctica.
