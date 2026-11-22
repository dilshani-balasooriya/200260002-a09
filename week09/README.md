# Student Mathematics Performance Prediction

## 1. Project Overview

This project develops a Machine Learning application to predict students' final mathematics grades using student demographic information and academic performance.

The project uses the UCI Student Performance Dataset and a Random Forest Regression model. A Flask web application provides a user-friendly interface where users can enter student information and receive predicted mathematics grades.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Regressor
- Flask
- Pickle
- HTML and CSS
- Git and GitHub

## 3. Dataset

**Dataset:** UCI Student Performance Dataset

**File:** `student-mat.csv`

The dataset contains 395 student records and 33 attributes.

The following seven features are used for prediction:

| Feature | Description |
|---|---|
| sex | Student's sex |
| age | Student's age |
| studytime | Weekly study time |
| failures | Number of past class failures |
| absences | Number of school absences |
| G1 | First period grade |
| G2 | Second period grade |

**Target variable:** `G3` – Final mathematics grade (0–20).

## 4. Machine Learning Workflow

1. Data ingestion – Load the student dataset and split it into training and testing datasets.
2. Data transformation – Encode categorical features and scale numerical features.
3. Model training – Train a Random Forest Regressor.
4. Model evaluation – Evaluate the model using Mean Absolute Error (MAE) and R² score.
5. Model serialization – Save the trained model and preprocessing object using Pickle.
6. Prediction – Load the saved model and generate predictions through Flask.

## 5. Project Structure

```text
week09/
│
├── artifacts/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── train.csv
│   └── test.csv
│
├── notebook/
│   └── data/
│       ├── student-mat.csv
│       ├── student-por.csv
│       └── student.txt
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   ├── predict_pipeline.py
│   │   └── train_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── templates/
│   └── home.html
│
├── app.py
├── requirements.txt
├── setup.py
└── README.md
```

## 6. Installation and Setup

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd week09
```

Create a virtual environment:

```bash
python -m venv .wk9
```

Activate the environment:

**Linux / Codespaces:**

```bash
source .wk9/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Train the Model

Run the training pipeline:

```bash
python -m src.pipeline.train_pipeline
```

The pipeline generates the following files inside the `artifacts/` directory:

- `model.pkl` – Trained Random Forest model.
- `preprocessor.pkl` – Fitted preprocessing object.
- `train.csv` – Training dataset.
- `test.csv` – Testing dataset.

## 8. Run the Flask Application

Start the Flask application:

```bash
python app.py
```

Open the application at:

```text
http://127.0.0.1:5001
```

In GitHub Codespaces, open forwarded port **5001** to access the web application.

## 9. Prediction

Users enter the following information through the web interface:

- Sex
- Age
- Study time
- Previous class failures
- Absences
- First period grade (G1)
- Second period grade (G2)

The application processes the input using the saved preprocessing object and predicts the student's final mathematics grade (G3).

## 10. Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- R² Score

These metrics help assess prediction error and how well the model explains variations in final mathematics grades.

## 11. Future Improvements

- Compare multiple regression algorithms.
- Improve model performance through hyperparameter tuning.
- Integrate MLflow for experiment tracking.
- Deploy the Flask application using AWS Elastic Beanstalk.
- Improve the user interface and prediction reporting.

## 12. Dataset Reference

UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/320/student+performance

---

**Project:** Week 09 – Model Deployment  
**Application:** Student Mathematics Performance Prediction  
**Model:** Random Forest Regression
