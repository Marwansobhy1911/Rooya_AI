import pandas as pd
import pickle
model = pickle.load(open("logistic_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = ['price', 'bedrooms', 'bathrooms', 'parking', 'furnishingstatus']

data = pd.DataFrame([[
    1750000, 3, 1, 0, 0
]], columns=features)
X_scaled = scaler.transform(data)
preds = model.predict(X_scaled)
print("Predictions:", preds)
