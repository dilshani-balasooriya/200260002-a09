import os
import pickle
import pandas as pd

class PredictPipeline:
    def predict(self, features):
        model_path = "artifacts/model.pkl"
        preprocessor_path = "artifacts/preprocessor.pkl"

        with open(model_path, "rb") as file:
            model = pickle.load(file)

        with open(preprocessor_path, "rb") as file:
            preprocessor = pickle.load(file)

        transformed_features = preprocessor.transform(features)
        predictions = model.predict(transformed_features)

        return predictions


class CustomData:
    def __init__(
        self, sex, age, studytime, failures,
        absences, G1, G2
    ):
        self.sex = sex
        self.age = age
        self.studytime = studytime
        self.failures = failures
        self.absences = absences
        self.G1 = G1
        self.G2 = G2

    def get_data_as_data_frame(self):
        return pd.DataFrame({
            "sex": [self.sex],
            "age": [self.age],
            "studytime": [self.studytime],
            "failures": [self.failures],
            "absences": [self.absences],
            "G1": [self.G1],
            "G2": [self.G2]
        })
