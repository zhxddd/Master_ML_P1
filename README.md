# ML Práctica 1

Grupo:

- Mario Carpena Moreno

- Zhuxun Dong

## Entorno

```bash
conda create -n ml-p1 python=3.12
conda activate ml-p1
pip install -r requirements.txt
python -m ipykernel install --user --name ml-p1 --display-name "Python (ml-p1)"
```

#   Descripción del proyecto

El proyecto consiste en intentar predecir el riesgo cardiovascular a partir de un dataset de naturaleza compleja.
Contaremos con 27 variables (tanto categóricas como numéricas) para intentar predecir esta variable, donde se emplean técnicas de análisis
y preproesamiento de datos, selección, entrenamiento y pruebas de diferentes modelos de aprendizaje para realizar en cojunto un modelado predictivo y análisis robusto frente a la naturaleza complicada de este dataset.

# Componentes del proyecto

Nuestro proyecto se divide en las siguientes carpetas:
- Data: Contiene el dataset y los splits de train y test.
- Docs: Contiene los documentos de la práctica.
- Notebooks: Aquí se encuentran los diferentes notebooks, correspondientes a cada parte con sus respectivo análsisis.
- results: Aquí se encuentran los csv generados con los resultados de rendimiento tanto de los modelos base como de los ensembles.
- src: En esta carpeta contamos con los diferentes scripts de python que nos permiten realizar las ejecuciones con las múltiples combinaciones de grid_search de cada parte y los esquemas de preprocesamiento y validación, permitiéndonos crear un pipeline para poder ejecutar múltiples pruebas con diferentes combinaciones de parámetros y esquemas de validación y preprocesamiento. Estas funciones son importadas y empleadas en los diferentes notebooks.
- Readme.md describe la evolución del planteamiento del problema, las decisiones de diseño y los avances, así como la descripción del proyecto y de sus componentes y las instrucciones para reproducirlo.
- requirements.txt: Documento con las versiones de liberías necesarias.

```bash
proyecto/
 ├──> data/
 │     ├──> enfermedad_cardiovascular.csv
 │     └──> split.json
 ├──> docs/
 │     ├──> P1_usoIA.pdf
 │     └──> P1_Memoria.pdf   
 │     └──> Documento_Planificacion.md 
 ├──> notebooks/
 │     ├──> 0_EDA.ipynb
 │     └──> 1_PRE.ipynb
 │     ├──> 2_Validacion.ipynb
 │     └──> 3_Base_models.ipynb
 │     ├──> 4_Ensambles.ipynb
 │     └──> 5_Comparativa.ipynb
 │     ├──> 6_Test_estadisticos.ipynb
 ├──> results/
 │     └──> base_models.csv
 │     └──> ensambles.csv 
 ├──> src/
 │     └──> config.py
 │     └──> data.py 
 │     └──> evaluation.py
 │     └──> models.py 
 │     └──> preprocessing.py
 └──> README.md
 └──> requirements.txt    
```
# Instrucciones para reproducirlo

- 1. Primero se debe crear un entorno virtual e instalar en él las versiones de las librerías especificadas en requirements.txt.
- 2. Ir accediendo a los diferentes notebooks e ir ejecutándolos.