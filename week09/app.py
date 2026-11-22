from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

@app.route("/")
def index():
    return render_template("home.html")

@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    data = CustomData(
        sex=request.form.get("sex"),
        age=float(request.form.get("age")),
        studytime=float(request.form.get("studytime")),
        failures=float(request.form.get("failures")),
        absences=float(request.form.get("absences")),
        G1=float(request.form.get("G1")),
        G2=float(request.form.get("G2"))
    )

    pred_df = data.get_data_as_data_frame()
    prediction = PredictPipeline().predict(pred_df)

    return render_template(
        "home.html",
        results=round(float(prediction[0]), 2)
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
