"""Carga de la serie diaria, particiones temporales y validación cruzada"""
import json

import pandas as pd
from skforecast.model_selection import TimeSeriesFold

from src.config import DATA_PATH, SPLIT_PATH, TARGET, STEPS, N_VAL, N_TEST, PARTICION


def load_data(path=DATA_PATH):
    """
    Carga la serie diaria limpia con índice de fechas y frecuencia diaria
    """
    df = pd.read_csv(path, index_col="fecha", parse_dates=True)
    return df.asfreq("D")


def make_split(index, n_val=N_VAL, n_test=N_TEST):
    """
    Calcula las fechas de inicio de validación y test de cada opción, contando
    semanas completas hacia atrás desde el final de la serie
    """
    particiones = {}
    for nombre, n in n_test.items():
        particiones[nombre] = {
            "inicio_val": str(index[-(n + n_val)].date()),
            "inicio_test": str(index[-n].date()),
        }
    return particiones


def save_split(particiones, path=SPLIT_PATH, steps=STEPS):
    """
    Guarda las fechas de corte en un fichero json
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"steps": steps, **particiones}, f, indent=2)


def load_split(particion=PARTICION, path=SPLIT_PATH):
    """
    Devuelve las fechas de inicio de validación y test de la opción indicada
    """
    with open(path, "r", encoding="utf-8") as f:
        split = json.load(f)
    p = split[particion]
    return pd.Timestamp(p["inicio_val"]), pd.Timestamp(p["inicio_test"])


def get_train_test_split(particion=PARTICION, exog_cols=None, data_path=DATA_PATH, split_path=SPLIT_PATH):
    """
    Separa la serie en train (entrenamiento + validación) y test según las fechas
    guardadas. Si se indican exog_cols, devuelve también las exógenas recortadas
    a las mismas fechas; si no, exog_train y exog_test son None.
    """
    df = load_data(data_path)
    _, inicio_test = load_split(particion, split_path)
    fin_train = inicio_test - pd.Timedelta(days=1)

    y_train, y_test = df[TARGET].loc[:fin_train], df[TARGET].loc[inicio_test:]

    exog_train = exog_test = None
    if exog_cols is not None:
        exog_train, exog_test = df[exog_cols].loc[:fin_train], df[exog_cols].loc[inicio_test:]

    return y_train, y_test, exog_train, exog_test


def get_imputed_days(data_path=DATA_PATH):
    """
    Días con demanda_real imputada, que no deben usarse para evaluar
    """
    df = load_data(data_path)
    return df.index[df["imputado"] == 1]


def make_cv(y_train, particion=PARTICION, steps=STEPS, fold_stride=7, refit=True, split_path=SPLIT_PATH, **kwargs):
    """
    Validación cruzada con ventana expansiva sobre y_train: entrena con todo lo
    anterior al inicio de la validación y avanza fold_stride días en cada fold.
    Con los valores por defecto son 52 folds de 7 días. kwargs se pasan a
    TimeSeriesFold (por ejemplo window_size o differentiation).
    """
    inicio_val, _ = load_split(particion, split_path)

    return TimeSeriesFold(
        steps=steps,
        initial_train_size=y_train.index.get_loc(inicio_val),
        fold_stride=fold_stride,
        refit=refit,
        fixed_train_size=False,
        **kwargs,
    )
