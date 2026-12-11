# ML Práctica 2: Demanda eléctrica

Grupo:

- Mario Carpena Moreno

- Zhuxun Dong

## Entorno

Entorno propio de P2: un venv con Python 3.12 y las versiones de `P2/requirements.txt`, siguiendo el tutorial otorgado por el profesorado. Desde la carpeta `P2/`:

```powershell
py -3.12 -m venv env
env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea la activación, ejecuta antes `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. En macOS/Linux: `python3.12 -m venv env` y `source env/bin/activate`; en macOS hace falta además `brew install libomp`.

Comprobación (debe mostrar `1.7.2 0.18.0 4.6.0`):

```powershell
python -c "import sklearn, skforecast, lightgbm; print(sklearn.__version__, skforecast.__version__, lightgbm.__version__)"
```

En VS Code o PyCharm, selecciona como intérprete `P2/env/Scripts/python.exe`.

### Con conda
Desde la carpeta `P2/`:

```bash
conda create -n ml-p2 python=3.12 -y
conda activate ml-p2
python -m pip install --upgrade pip
pip install -r requirements.txt
```
## Datos

Datos de Red Eléctrica de España (REE), en `data/`:

- `ree_horario.csv`: serie horaria desde 2021 con `fecha_hora`, `demanda_prevista`, `demanda_programada`, `demanda_real`, `precio_spot` y `pvpc`.
- `ree_generacion_diaria.csv`: generación diaria por tecnología (`gen_*`).

#   Descripción del proyecto

El precio semanal de la demanda energética, forma parte de las cuestiones diarias de interés de la mayoría de población, por lo que poder estimar su precio o evolución del mismo representa un problema de alto interés para consumidores y empresas. Este trabajo intenta usar diferentes variables para tratar de lograr este objetivo.

El presente trabajo se organiza de la siguiente forma: en Materiales se describe el dataset y su análisis exploratorio, en Métodos, el preprocesamiento, los modelos y el esquema de validación, en Análisis de resultados se comparan los modelos y los esquemas de preprocesamiento, y se evalúan los mejores sobre el conjunto de test, por último, se discuten los resultados, sus limitaciones y posibles mejoras.

## Estructura
Nuestro proyecto se divide en las siguientes carpetas:
- Data: Contiene el dataset y los splits de train y test.
- Docs: Contiene los documentos de la práctica.
- Notebooks: Aquí se encuentran los diferentes notebooks, correspondientes a cada parte con sus respectivo análsisis.
- results: Aquí se encuentran los csv generados con los resultados.
- src: En esta carpeta contamos con los diferentes scripts de python que son empleados en los diferentes notebooks siguiendo nuestro esquema de ejecución.
- Readme.md describe la evolución del planteamiento del problema, las decisiones de diseño y los avances, así como la descripción del proyecto y de sus componentes y las instrucciones para reproducirlo.
- requirements.txt: Documento con las versiones de liberías necesarias.
```bash
proyecto/
 ├──> data/
 │     ├──> ree_diario.csv
 │     └──> ree_horario.csv
 |     └──> ree_generacion_diaria.csv
 |     └──> split.json
 ├──> docs/
 │     ├──> P2_usoIA.pdf
 │     └──> P2_Memoria.pdf   
 │     └──> Documento_Planificacion.md 
 ├──> notebooks/
 │     ├──> 0_EDA.ipynb
 │     └──> 1_PRE.ipynb
 │     ├──> 2_FEAT.ipynb
 │     └──> 3_Modelos.ipynb
 │     ├──> 4_TestEstadistico.ipynb
 ├──> results/
 │     └──> 2_FEAT_validacion.csv
 |     └──> 3_Modelos_test.csv
 |     └──> 3_Modelos_validacion.csv
 |     └──> 4_Estadistica_dm_global.csv
 ├──> src/
 │     └──> config.py
 │     └──> data.py 
 │     └──> evaluation.py
 │     └──> models.py 
 │     └──> features.py
 └──> README.md
 └──> requirements.txt    
```

# Instrucciones para reproducirlo

- 1. Primero se debe crear un entorno virtual e instalar en él las versiones de las librerías especificadas en requirements.txt.
- 2. Ir accediendo a los diferentes notebooks e ir ejecutándolos.
 
## Planificación

Pendiente.
