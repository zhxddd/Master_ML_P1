import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import NeighbourhoodCleaningRule
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.config import (
    NUMERIC_COLS, BINARY_COLS, NOMINAL_COLS, ORDINAL_COLS, CATEGORICAL_COLS,
    PLAUSIBLE_RANGES, SEED,
)

NOMINAL_CATEGORIES = {
    "tipo_alimentacion": ["Mediterránea", "Occidental", "Vegetariana", "Baja en carbohidratos"],
    "antecedentes_familiares_tipo": ["Ninguno", "Materno", "Paterno", "Ambos"],
}

COLS_LOG = ["colesterol_total", "acido_urico", "presion_sistolica", "proteina_c_reactiva"]

# Columnas que SMOTE-NC no debe interpolar: nominales, ordinal y binarias
CATEGORICAS_SMOTE = CATEGORICAL_COLS + BINARY_COLS


def recortar(X):
    """Lleva los valores imposibles al límite más cercano de PLAUSIBLE_RANGES."""
    X = X.copy()
    for col in X.columns:
        X[col] = X[col].clip(*PLAUSIBLE_RANGES[col])
    return X


def transformar(X):
    """log1p en las cuatro variables de cola derecha y raíz cuadrada en triglicéridos."""
    X = X.copy()
    X[COLS_LOG] = np.log1p(X[COLS_LOG])
    X["trigliceridos"] = np.sqrt(X["trigliceridos"])
    return X


def revertir_nominales(X):
    """Devuelve las nominales de su código provisional a la categoría original (texto)."""
    X = X.copy()
    for col in X.columns:
        X[col] = X[col].round().astype(int).map(dict(enumerate(NOMINAL_CATEGORIES[col])))
    return X


def build_preprocessing(transformacion=True):
    """
    Paso "pre": deja todas las columnas en números, todavía SIN imputar.

    - Numéricas: recorte -> transformación (opcional) -> escalado.
    - Nominales: OrdinalEncoder, solo para poder imputar y balancear. El one-hot va en build_post().
    - Ordinal (nivel_actividad): OrdinalEncoder con el orden de ORDINAL_COLS.
    - Binarias: pasan tal cual.
    """
    paso_transformacion = (
        FunctionTransformer(transformar, feature_names_out="one-to-one")
        if transformacion
        else "passthrough"
    )

    numericas = Pipeline(
        [
            ("recorte", FunctionTransformer(recortar, feature_names_out="one-to-one")),
            ("transformacion", paso_transformacion),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numericas, NUMERIC_COLS),
            ("nom", OrdinalEncoder(categories=[NOMINAL_CATEGORIES[c] for c in NOMINAL_COLS]), NOMINAL_COLS),
            ("ord", OrdinalEncoder(categories=list(ORDINAL_COLS.values())), list(ORDINAL_COLS)),
            ("bin", "passthrough", BINARY_COLS),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_imputer(metodo="median"):
    """Paso "impute": imputa con todas las columnas juntas, después de "pre"."""
    imputadores = {
        "median": SimpleImputer(strategy="median"),
        "mean": SimpleImputer(strategy="mean"),
        "knn": KNNImputer(n_neighbors=5, weights="uniform"),
    }
    return imputadores[metodo].set_output(transform="pandas")


def build_post():
    """Paso "post": revierte el código y aplica one-hot de las nominales, después del balanceo. La ordinal ya está codificada."""
    nominales = Pipeline(
        [
            ("revertir", FunctionTransformer(revertir_nominales, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [("nom", nominales, NOMINAL_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_smote():
    return SMOTENC(categorical_features=CATEGORICAS_SMOTE, random_state=SEED)


# Cada receta cambia una sola cosa respecto a "base".
# Orden en el Pipeline: pre -> impute -> balance -> post -> clean -> modelo
PREPROCESSINGS = {
    "base": {
        "pre": build_preprocessing(),
        "impute": build_imputer("median"),
        "balance": None,
        "post": build_post(),
    },
    "sin_transformar": {
        "pre": build_preprocessing(transformacion=False),
        "impute": build_imputer("median"),
        "balance": None,
        "post": build_post(),
    },
    "knn": {
        "pre": build_preprocessing(),
        "impute": build_imputer("knn"),
        "balance": None,
        "post": build_post(),
    },
    "cw": {
        "pre": build_preprocessing(),
        "impute": build_imputer("median"),
        "balance": "class_weight",
        "post": build_post(),
    },
    "smote_nc": {
        "pre": build_preprocessing(),
        "impute": build_imputer("median"),
        "balance": build_smote(),
        "post": build_post(),
    },
    "smote_ncr": {
        "pre": build_preprocessing(),
        "impute": build_imputer("median"),
        "balance": build_smote(),
        "post": build_post(),
        "clean": NeighbourhoodCleaningRule(n_neighbors=3),
    },
}
