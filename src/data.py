import json
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH, TARGET, SPLIT_PATH,
    FEATURES, TEST_SIZE, SEED
)

def load_data(path = DATA_PATH):
    """
    Carga los datos del csv
    """
    df = pd.read_csv(path)

    X = df[FEATURES]
    y = df[TARGET]

    return X, y

def make_split(X, y, test_size = TEST_SIZE, random_state = SEED):
    """
    Hacer los splits según la configuración establecida en config.py
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify = y)
    
    return X_train.index, X_test.index #Guardamos indices en vez del df simplemente por limpieza...

def save_split(train_idx, test_idx, path = SPLIT_PATH):
    """
    Guardar los indices del split en un fichero json
    """
    split = {"train": train_idx.to_list(), "test": test_idx.to_list()}

    with open(path, "w") as f:
        json.dump(split, f)


def get_train_test_split(data_path = DATA_PATH, split_path=SPLIT_PATH):
    """
    Hacer el split de datos en funcion de los indices guardados anteriormente, con tamaño de test y random state fijadas en config, y stratify en target
    """
    X, y = load_data(data_path)

    with open(split_path, "r") as f:
        split = json.load(f)
    
    X_train, X_test = X.loc[split['train']], X.loc[split['test']]
    y_train, y_test = y.loc[split['train']], y.loc[split['test']]

    return X_train, X_test, y_train, y_test

