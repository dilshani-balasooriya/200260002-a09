import os
import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    "sex", "age", "studytime", "failures",
    "absences", "G1", "G2"
]

def initiate_data_transformation():
    os.makedirs("artifacts", exist_ok=True)

    train_data = pd.read_csv("artifacts/train.csv")
    test_data = pd.read_csv("artifacts/test.csv")

    X_train = train_data[FEATURES]
    X_test = test_data[FEATURES]

    categorical_features = ["sex"]
    numerical_features = [
        "age", "studytime", "failures",
        "absences", "G1", "G2"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical",
             OneHotEncoder(handle_unknown="ignore"),
             categorical_features),
            ("numerical", StandardScaler(), numerical_features)
        ]
    )

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    with open("artifacts/preprocessor.pkl", "wb") as file:
        pickle.dump(preprocessor, file)

    y_train = train_data["G3"]
    y_test = test_data["G3"]

    return X_train_transformed, X_test_transformed, y_train, y_test

if __name__ == "__main__":
    initiate_data_transformation()
