# ===================== Cell 37: Flask App (app.py) =====================

from flask import Flask, request, jsonify   # Flask: the web framework, request: reads the input, jsonify: returns the answer as JSON
import pickle                                # loads the saved models (Lab 8)
import numpy as np                           # np.exp turns the log price back into SAR
import pandas as pd                          # builds a table from the input car

app = Flask(__name__)   # create the Flask app

with open('price_model.pkl', 'rb') as f:   # open the saved regression file for reading in binary mode
    price_bundle = pickle.load(f)          # load the SVR model and its preprocessing
with open('gear_model.pkl', 'rb') as f:    # open the saved classification file
    gear_bundle = pickle.load(f)           # load the Random Forest model and its preprocessing


def prepare_input(data, bundle):                                          # prepares one new car exactly like the training data
    car = pd.DataFrame([data])                                            # turn the input (a dictionary) into a table with one row
    car['Make'] = car['Make'].replace(bundle['rare_makes'], 'Other')      # a rare brand becomes 'Other'
    car = pd.get_dummies(car, columns=bundle['cat_cols'], dtype=int)      # one-hot encoding
    car = car.reindex(columns=bundle['columns'], fill_value=0)            # exactly the same columns as in training
    if 'Negotiable' in car.columns:                                       # only the gear model uses Negotiable
        car['Negotiable'] = car['Negotiable'].astype(int)                 # True/False -> 1/0
    car[bundle['num_cols']] = bundle['scaler'].transform(car[bundle['num_cols']])   # scale with the training mean and std
    return car                                                            # the car is ready for the model


@app.route('/predict_price', methods=['POST'])                         # route 1: the best regression model
def predict_price():
    data = request.get_json()                                          # read the car sent in the request
    print('Price request:', data, flush=True)                          # write the input in the container logs
    car = prepare_input(data, price_bundle)                            # prepare the car
    price = float(np.exp(price_bundle['model'].predict(car)[0]))       # predict log(price), then np.exp turns it into SAR
    print('Predicted price:', round(price), flush=True)                # write the result in the container logs
    return jsonify({'predicted_price_SAR': round(price)})              # send the answer back as JSON


@app.route('/predict_gear', methods=['POST'])                          # route 2: the best classification model
def predict_gear():
    data = request.get_json()                                          # read the car sent in the request
    print('Gear request:', data, flush=True)                           # write the input in the container logs
    car = prepare_input(data, gear_bundle)                             # prepare the car
    gear = str(gear_bundle['model'].predict(car)[0])                   # predict the gear type
    print('Predicted gear type:', gear, flush=True)                    # write the result in the container logs
    return jsonify({'predicted_gear_type': gear})                      # send the answer back as JSON


if __name__ == '__main__':                     # runs only when we start the file with: python app.py
    app.run(host='0.0.0.0', port=5000)         # 0.0.0.0 = accept requests from outside the container, on port 5000
