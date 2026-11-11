"""Constantes compartidas por todos los notebooks y módulos de src"""
from pathlib import Path

# Rutas
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "enfermedad_cardiovascular.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
<<<<<<< HEAD
PLAUSIBLE_RANGES = {
    "edad":                         (18, 110),     # cohorte adulta; >110 años es excepcional
    "presion_sistolica":            (70, 250),     # mmHg
    "presion_diastolica":           (40, 150),     # mmHg
    "colesterol_total":             (70, 700),     # mg/dL (≈ 2–18 mmol/L)
    "colesterol_hdl":               (10, 230),     # mg/dL (≈ 0.3–6 mmol/L)
    "colesterol_ldl":               (10, 600),     # mg/dL; mínimo bajo por estatinas/iPCSK9
    "trigliceridos":                (20, 2500),    # mg/dL
    "glucosa_ayunas":               (40, 600),     # mg/dL; >600 = estado hiperosmolar
    "indice_masa_corporal":         (12, 80),      # kg/m²
    "frecuencia_cardiaca_reposo":   (30, 150),     # lpm; ~30 en deportistas de fondo
    "horas_sueno_diarias":          (2, 16),       # h/día (autodeclarado)
    "consumo_alcohol_semanal":      (0, 200),      # unidades/semana (≈ 1 botella de destilado/día)
    "anos_fumador":                 (0, 90),       # años; además: anos_fumador <= edad - 10
    "proteina_c_reactiva":          (0, 300),      # mg/L; >10 = proceso agudo, no error
    "acido_urico":                  (0.5, 20),     # mg/dL
    "clearance_creatinina":         (5, 200),      # mL/min
    "frecuencia_ejercicio_semanal": (0, 7),        # días/semana (por definición)
    "perimetro_cintura":            (50, 180),     # cm
    "hemoglobina_glicosilada":      (3, 20),       # % (NGSP)
}
=======
SPLIT_PATH = ROOT / "data" / "split.json"

>>>>>>> 7a1cdd945817dd83eedc60a84799738d6b2b1c8e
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

<<<<<<< HEAD
PLAUSIBLE_RANGES = {
    "edad": (18, 110),
    "presion_sistolica": (70, 250),
    "presion_diastolica": (40, 150),
    "colesterol_total": (70, 700),
    "colesterol_hdl": (10, 230),
    "colesterol_ldl": (10, 600),
    "trigliceridos": (20, 2500),
    "glucosa_ayunas": (40, 600),
    "indice_masa_corporal": (12, 80),
    "frecuencia_cardiaca_reposo": (30, 150),
    "horas_sueno_diarias": (2, 16),
    "consumo_alcohol_semanal": (0, 200),
    "anos_fumador": (0, 90),
    "proteina_c_reactiva": (0, 300),
    "acido_urico": (0.5, 20),
    "clearance_creatinina": (5, 200),
    "frecuencia_ejercicio_semanal": (0, 7),
    "perimetro_cintura": (50, 180),
    "hemoglobina_glicosilada": (3, 20),
}
=======
#Esquema de validacion
N_FOLDS = 10
>>>>>>> 7a1cdd945817dd83eedc60a84799738d6b2b1c8e
