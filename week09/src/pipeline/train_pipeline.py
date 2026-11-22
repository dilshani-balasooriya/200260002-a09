from src.components.data_ingestion import initiate_data_ingestion
from src.components.data_transformation import initiate_data_transformation
from src.components.model_trainer import initiate_model_trainer

def run_training_pipeline():
    print("Starting training pipeline...")

    initiate_data_ingestion()

    X_train, X_test, y_train, y_test = initiate_data_transformation()

    initiate_model_trainer(X_train, X_test, y_train, y_test)

    print("Training pipeline completed successfully.")

if __name__ == "__main__":
    run_training_pipeline()
