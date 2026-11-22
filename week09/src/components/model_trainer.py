import os
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def initiate_model_trainer(X_train, X_test, y_train, y_test):
    os.makedirs("artifacts", exist_ok=True)

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Model training completed.")
    print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

    with open("artifacts/model.pkl", "wb") as file:
        pickle.dump(model, file)

    return model
