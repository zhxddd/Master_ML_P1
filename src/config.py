"""Constantes compartidas por todos los notebooks y módulos de src"""
from pathlib import Path

# Rutas
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "enfermedad_cardiovascular.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
SPLIT_PATH = ROOT / "data" / "split.json"

# Reproducibilidad
SEED = 42
TEST_SIZE = 0.2

# Variable objetivo
TARGET = "riesgo_cardiovascular"
CLASS_NAMES = {0: "Bajo", 1: "Moderado", 2: "Alto"}

# Variables
NUMERIC_COLS = [
    "edad", "presion_sistolica", "presion_diastolica", "colesterol_total",
    "colesterol_hdl", "colesterol_ldl", "trigliceridos", "glucosa_ayunas",
    "indice_masa_corporal", "frecuencia_cardiaca_reposo", "horas_sueno_diarias",
    "consumo_alcohol_semanal", "anos_fumador", "proteina_c_reactiva",
    "acido_urico", "clearance_creatinina", "frecuencia_ejercicio_semanal",
    "perimetro_cintura", "hemoglobina_glicosilada",
]
BINARY_COLS = [
    "fumador_actual", "hipertension_previa", "diabetes_mellitus",
    "tratamiento_estatinas", "uso_antihipertensivos",
]
NOMINAL_COLS = ["tipo_alimentacion", "antecedentes_familiares_tipo"]

# nivel_actividad tiene un orden natural, así que se trata como ordinal
ORDINAL_COLS = {
    "nivel_actividad": [
        "Sedentario", "Ligeramente activo", "Moderadamente activo", "Muy activo",
    ],
}
CATEGORICAL_COLS = NOMINAL_COLS + list(ORDINAL_COLS)
FEATURES = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS

#Esquema de validacion
N_OUTER = 10
N_INNER = 5