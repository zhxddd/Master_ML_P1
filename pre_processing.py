### Librerías 
from src.config import (
    DATA_PATH, TARGET, CLASS_NAMES,
    NUMERIC_COLS, BINARY_COLS, NOMINAL_COLS, ORDINAL_COLS, CATEGORICAL_COLS, FEATURES,
)
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OrdinalEncoder
import pandas as pd
from sklearn.impute import KNNImputer
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import NeighbourhoodCleaningRule
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.experimental import enable_iterative_imputer  # Se requiere para habilitar IterativeImputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
#VARIABLES LOCALES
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
# Función Principal

def build_preprocessing_pipeline(df, NUMERIC_COLS, CATEGORICAL_COLS, eleccion_estrategia_imputar = "knn",
                                 eleccion_estrategia_balanceo = True):
    """
    Construye un pipeline de preprocesamiento para un DataFrame dado.

    Args:
        df (pd.DataFrame): El DataFrame a preprocesar.
        NUMERIC_COLS (list): Lista de nombres de columnas numéricas.
        CATEGORICAL_COLS (list): Lista de nombres de columnas categóricas.
    Returns:
        pd.DataFrame: El DataFrame preprocesado.
    """
    # Eliminación de valores imposibles
    for col, (lower, upper) in PLAUSIBLE_RANGES.items():
        df[col] = df[col].clip(lower=lower, upper=upper)
        
    # Tratamiento de valores atípicos
    col_atipicos = ["colesterol_total", "acido_urico", "presion_sistolica", "proteina_c_reactiva"]
    df[col_atipicos] = df[col_atipicos].apply(lambda x: np.log1p(x))
    df['trigliceridos'] = np.sqrt(df['trigliceridos'])
    
    # Estandarización de valores numéricos mediante Z-score
    df[NUMERIC_COLS] = StandardScaler(with_mean=True, with_std=True).fit_transform(df[NUMERIC_COLS])

    # Codificación de variables categóricas 
    encoder_ordinal = OrdinalEncoder() 
    df_ordinal = encoder_ordinal.fit_transform(df[CATEGORICAL_COLS])
    df_imputado = pd.DataFrame(df_ordinal, columns=encoder_ordinal.get_feature_names_out(CATEGORICAL_COLS))
    df_imputado_or = pd.concat([df.drop(columns=CATEGORICAL_COLS), df_imputado], axis=1)
    df_imputado_or = pd.DataFrame(df_imputado_or.drop(columns=['riesgo_cardiovascular']), columns=df_imputado_or.columns.drop('riesgo_cardiovascular'))
    
    if eleccion_estrategia_imputar == "knn":
        
        imputer = KNNImputer(n_neighbors=5, weights="uniform")
        df_imputado = imputer.fit_transform(df_imputado_or)
        # KNNImputer devuelve un array numpy, así que debemos pasarlo a df
        df_imputado = pd.DataFrame(df_imputado, columns=df_imputado_or.columns)
        df_imputado['riesgo_cardiovascular'] = df['riesgo_cardiovascular'].values
        df_imputado = pd.concat([df_imputado.drop(columns=CATEGORICAL_COLS), df[CATEGORICAL_COLS]], axis=1)

    elif eleccion_estrategia_imputar == "median":
        df_imputado2 = df_imputado_or.fillna(df_imputado_or.median())
        df_imputado2['riesgo_cardiovascular'] = df['riesgo_cardiovascular'].values
        df_imputado = pd.concat([df_imputado2.drop(columns=CATEGORICAL_COLS), df[CATEGORICAL_COLS]], axis=1)
    
    elif eleccion_estrategia_imputar == "RandomForest":
        rf_imputer = IterativeImputer(
        estimator=RandomForestRegressor(),
        max_iter=10,
        random_state=42
        )
        imputed_array = rf_imputer.fit_transform(df_imputado_or)

        df_imputado3 = pd.DataFrame(imputed_array, columns=df_imputado_or.columns)
        df_imputado3['riesgo_cardiovascular'] = df['riesgo_cardiovascular'].values
        df_imputado = pd.concat([df_imputado3.drop(columns=CATEGORICAL_COLS), df[CATEGORICAL_COLS]], axis=1)
        
    elif eleccion_estrategia_imputar == "mean":
        df_imputado4 = df_imputado_or.fillna(df_imputado_or.mean())
        df_imputado4['riesgo_cardiovascular'] = df['riesgo_cardiovascular'].values
        df_imputado = pd.concat([df_imputado4.drop(columns=CATEGORICAL_COLS), df[CATEGORICAL_COLS]], axis=1)
        
        
    if eleccion_estrategia_balanceo:
        #Debemos obtener los índices de las columnas categóricas para pasarlas a SMOTENC
        categorical_indices = [FEATURES.index(col) for col in CATEGORICAL_COLS if col in FEATURES]
        smote_nc = SMOTENC(categorical_features=categorical_indices, sampling_strategy='auto', random_state=42)
        X_resampled, y_resampled = smote_nc.fit_resample(df_imputado[FEATURES], df_imputado[TARGET])
        # Pasamos de nuevo a df las features y no el target ya que es son números
        X_resampled_numeric = pd.DataFrame(X_resampled, columns=FEATURES)
        # Codificación Variables Dummy de las variables categóricas

        # Tenemos las columnas categóricas en la variable CATEGORICAL_COLS
        encoder = OneHotEncoder(drop='first', sparse_output=False) # drop='first' para evitar la trampa de las variables ficticias
        encoder2 = OrdinalEncoder() # Para las variables ordinales
        X_resampled_numeric_ = encoder.fit_transform(X_resampled_numeric[['tipo_alimentacion', 'antecedentes_familiares_tipo']])
        X_resampled_numeric_df1 = pd.DataFrame(X_resampled_numeric_, columns=encoder.get_feature_names_out(['tipo_alimentacion', 'antecedentes_familiares_tipo']))
        X_resampled_numeric_2 = encoder2.fit_transform(X_resampled_numeric[['nivel_actividad']])
        X_resampled_numeric_df2 = pd.DataFrame(X_resampled_numeric_2, columns=encoder2.get_feature_names_out(['nivel_actividad']))
        # Concatenamos los DataFrames resultantes
        X_resampled_numeric_final = pd.concat([X_resampled_numeric.drop(columns=['tipo_alimentacion', 'antecedentes_familiares_tipo', 'nivel_actividad']), X_resampled_numeric_df1, X_resampled_numeric_df2], axis=1)
        # Ahora aplicamos NRC para limpiar los datos
        total_values_target = y_resampled.nunique()
        ncr = NeighbourhoodCleaningRule(sampling_strategy='auto', n_neighbors=total_values_target, n_jobs=-1)
        X_cleaned, y_cleaned = ncr.fit_resample(X_resampled_numeric_final, y_resampled)
        #Volvemos a pasarlo a Dataframe
        df = pd.concat([X_cleaned, y_cleaned], axis=1)
    elif not eleccion_estrategia_balanceo:
        encoder = OneHotEncoder(drop='first', sparse_output=False) # drop='first' para evitar la trampa de las variables ficticias
        encoder2 = OrdinalEncoder() # Para las variables ordinales
        df_1 = encoder.fit_transform(df_imputado[['tipo_alimentacion', 'antecedentes_familiares_tipo']])
        df_1 = pd.DataFrame(df_1, columns=encoder.get_feature_names_out(['tipo_alimentacion', 'antecedentes_familiares_tipo']))
        df_2 = encoder2.fit_transform(df_imputado[['nivel_actividad']])
        df_2 = pd.DataFrame(df_2, columns=encoder2.get_feature_names_out(['nivel_actividad']))
        # Concatenamos los DataFrames resultantes
        df = pd.concat([df_imputado.drop(columns=['tipo_alimentacion', 'antecedentes_familiares_tipo', 'nivel_actividad']), df_1, df_2], axis=1)
    # Guardamos el DataFrame preprocesado en un archivo CSV
    df.to_csv("data/df_preprocesado.csv", index=False)
    print("Preprocesamiento completado. DataFrame preprocesado guardado en 'data/df_preprocesado.csv'.")
    
        
if __name__ == "__main__":
    # Cargar el DataFrame desde un archivo CSV
    df = pd.read_csv(DATA_PATH)
    # Llamar a la función de preprocesamiento
    build_preprocessing_pipeline(df, NUMERIC_COLS, CATEGORICAL_COLS, eleccion_estrategia_imputar="mean", eleccion_estrategia_balanceo=True)
    
