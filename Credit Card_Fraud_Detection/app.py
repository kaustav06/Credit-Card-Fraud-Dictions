from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("model/fraud_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    amount = float(request.form['amount'])

    # Model expects 29 features
    features = np.zeros(29)
    features[28] = amount   # Amount column

    prediction = model.predict([features])[0]

    if prediction == 1:
        result = "🚨 Fraudulent Transaction Detected!"
    else:
        result = "✅ Transaction is Safe"

    return render_template('index.html', result=result)


if __name__ == "__main__":
    app.run(debug=True)
