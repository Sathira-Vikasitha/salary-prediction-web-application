from flask import Flask, request, render_template
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


app = Flask(__name__)

model = joblib.load("salaryModel.pkl")
poly = joblib.load("poly.pkl")

@app.route('/')
@app.route('/home')
def home_page():
    return render_template('home.html')


@app.route("/predict", methods=["POST"])
def predict():
    level = float(request.form["level"])
    new_data = np.array([[level]])
    new_data_poly = poly.transform(new_data)
    prediction = model.predict(new_data_poly)
    return f"<h3>Predicted Salary: {prediction[0]:,.2f}</h3>"

if __name__ == "__main__":
    app.run(debug=True)
