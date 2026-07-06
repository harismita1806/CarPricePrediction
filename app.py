from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    year = int(request.form["year"])
    present = float(request.form["present"])
    kms = int(request.form["kms"])
    owner = int(request.form["owner"])

    fuel = request.form["fuel"]
    seller = request.form["seller"]
    transmission = request.form["transmission"]

    df = pd.DataFrame({
        "Year":[year],
        "Present_Price":[present],
        "Kms_Driven":[kms],
        "Owner":[owner],
        "Fuel_Type_Diesel":[1 if fuel=="Diesel" else 0],
        "Fuel_Type_Petrol":[1 if fuel=="Petrol" else 0],
        "Seller_Type_Individual":[1 if seller=="Individual" else 0],
        "Transmission_Manual":[1 if transmission=="Manual" else 0]
    })

    result = model.predict(df)

    return render_template(
        "index.html",
        prediction=round(result[0],2)
    )

if __name__=="__main__":
    app.run(debug=True)