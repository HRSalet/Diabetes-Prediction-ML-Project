import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

scaler = pickle.load(open('models/standardscaler.pkl','rb'))
model = pickle.load(open('models/modelforpredict.pkl','rb'))

# Route for homepage
@app.route('/')

def index():
    return render_template('index.html')

# Route for predict data page
@app.route('/predictdata', methods=['GET','POST'])

def predict_datapoint():
    result = ""
    if request.method == 'POST':
        Pregnancies = int(request.form.get("Pregnancies"))
        Glucose = float(request.form.get("Glucose"))
        BloodPressure = float(request.form.get("BloodPressure"))
        SkinThickness = float(request.form.get("SkinThickness"))
        Insulin = float(request.form.get("Insulin"))
        BMI = float(request.form.get("BMI"))
        DPF = float(request.form.get("DiabetesPedigreeFunction"))
        Age = float(request.form.get("Age"))

        new_data = scaler.transform([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DPF,Age]])
        predict = model.predict(new_data)

        if predict[0] == 1:
            result = 'Diabetic'
        else:
            result = 'Non-Diabetic'

        return render_template('single_prediction.html',result=result)
    else:
        return render_template('predict.html')



if __name__=="__main__":
    app.run(debug=True)