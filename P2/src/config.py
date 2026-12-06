"""Constantes compartidas por todos los notebooks y módulos de src"""
from pathlib import Path

# Rutas
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "ree_diario.csv" # serie diaria limpia (sale de 1_PRE)
SPLIT_PATH = DATA_DIR / "split.json" # fechas de corte (sale de 1_PRE)
RESULTS_DIR = ROOT / "results"

# Problema
TARGET = "demanda_real"
STEPS = 7 # horizonte t+1, ..., t+7

# Particiones (validación de 52 semanas y dos opciones de test, en semanas completas)
N_VAL = 52 * 7
N_TEST = {
    "test_26sem": 26 * 7, # 03/07/2023 - 31/12/2023
    "test_52sem": 52 * 7, # 02/01/2023 - 31/12/2023
}
PARTICION = "test_26sem" # opción por defecto

# Festivos nacionales comunes (2021-2023)
FESTIVOS = [
    "2021-01-01", "2021-01-06", "2021-04-02", "2021-05-01", "2021-08-15",
    "2021-10-12", "2021-11-01", "2021-12-06", "2021-12-08", "2021-12-25",
    "2022-01-01", "2022-01-06", "2022-04-15", "2022-05-01", "2022-08-15",
    "2022-10-12", "2022-11-01", "2022-12-06", "2022-12-08", "2022-12-25",
    "2023-01-01", "2023-01-06", "2023-04-07", "2023-05-01", "2023-08-15",
    "2023-10-12", "2023-11-01", "2023-12-06", "2023-12-08", "2023-12-25",
    "2024-01-01", "2024-01-06",
]

# Festivos no nacionales compartidos por muchas comunidades autónomas (2021-2023):
# Jueves Santo, Lunes de Pascua y el traslado al lunes de la Navidad de 2022
# (25/12/2022 cayó en domingo)
FESTIVOS_REGIONALES = [
    "2021-04-01", "2022-04-14", "2023-04-06",  # Jueves Santo
    "2021-04-05", "2022-04-18", "2023-04-10",  # Lunes de Pascua
    "2022-12-26",                              # traslado de Navidad
]

# Selección de variables (sale de 2_FEAT)
LAGS = 14  # retardos de demanda_real: y_t, ..., y_{t-13}
EXOG_COLS = [  # variables de calendario de src/features.py, usadas como exógenas
    "dia_semana", "dia_festivo", "no_laborable", "dia_anyo_sin", "dia_anyo_cos", "mes",
]

SEED = 42
