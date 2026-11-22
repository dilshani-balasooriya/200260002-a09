import os
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "sex", "age", "studytime", "failures",
    "absences", "G1", "G2"
]
TARGET = "G3"

def initiate_data_ingestion():
    os.makedirs("artifacts", exist_ok=True)

    data = pd.read_csv("notebook/data/student-mat.csv", sep=";")
    data = data[FEATURES + [TARGET]].dropna()

    train_set, test_set = train_test_split(
        data, test_size=0.2, random_state=42
    )

    train_set.to_csv("artifacts/train.csv", index=False)
    test_set.to_csv("artifacts/test.csv", index=False)

    print("Data ingestion completed.")
    print("Training rows:", len(train_set))
    print("Testing rows:", len(test_set))

if __name__ == "__main__":
    initiate_data_ingestion()
