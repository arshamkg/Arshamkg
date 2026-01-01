from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("diabetes_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        age = int(request.form["age"])
        weight = float(request.form["weight_kg"])
        height = float(request.form["height_cm"])
        cholesterol = int(request.form["cholesterol"])

        bmi = weight / (height / 100) ** 2

        data = [[age, cholesterol, bmi]]

        result = model.predict(data)[0]

        prediction = "ریسک دیابت بالا" if result == 1 else "ریسک دیابت پایین"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
