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

## Estructura

```bash
P2/
 ├──> data/        # CSV de REE
 ├──> docs/        # planificación, memoria, uso de IA
 ├──> notebooks/   # EDA, preprocesamiento, modelos...
 ├──> results/     # CSV con resultados
 └──> src/         # módulos compartidos por los notebooks (pendiente)
```

## Planificación

Pendiente.
