from flask import Flask, render_template, request
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')
app = Flask(__name__, static_folder='static')
model = pickle.load(open("logistic_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = ['price', 'bedrooms', 'bathrooms', 'parking', 'furnishingstatus']
furnishing_map = {
    "unfurnished": 0,
    "semi-furnished": 1,
    "furnished": 2
}
parking_map = {
    "yes": 1,
    "no": 0
}
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")
@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("file")
        if file and file.filename != "":
            if file.filename.endswith(".csv"):
                df = pd.read_csv(file)
            else:
                df = pd.read_excel(file)
            if df['parking'].dtype == 'O':
                df['parking'] = df['parking'].map(parking_map)
            if df['furnishingstatus'].dtype == 'O':
                df['furnishingstatus'] = df['furnishingstatus'].map(furnishing_map)
            df = df.dropna(subset=features)
            if df.empty:
                return render_template("results.html", prediction="Error: All rows had missing values!")
            X_scaled = scaler.transform(df[features])
            preds = model.predict(X_scaled)
            prob = model.predict_proba(X_scaled) * 100
            df['Prediction'] = preds
            df['Prob_Not_Sold'] = prob[:, 0].round(2)
            df['Prob_Sold'] = prob[:, 1].round(2)
            sold_percent = round((df['Prediction'].sum() / len(df)) * 100, 2)
            not_sold_percent = 100 - sold_percent
            summary_percentages = [not_sold_percent, sold_percent]
            if sold_percent < 50:
                final_recommendation = "Do NOT invest"
            elif sold_percent <= 70:
                final_recommendation = "Risky Investment"
            else:
                final_recommendation = "Good Investment"
            results = df.to_html(classes="table table-striped", index=False)
            return render_template(
                "results.html",
                prediction="File processed successfully",
                table=results,
                summary_percentages=summary_percentages,
                final_recommendation=final_recommendation
            )
        else:
            price = float(request.form.get("price"))
            bedrooms = int(request.form.get("bedrooms"))
            bathrooms = int(request.form.get("bathrooms"))
            parking = parking_map[request.form.get("parking").lower()]
            furnishingstatus = furnishing_map[request.form.get("furnishingstatus").lower()]
            input_data = [[price, bedrooms, bathrooms, parking, furnishingstatus]]
            X_scaled = scaler.transform(input_data)
            preds = model.predict(X_scaled)
            prob = model.predict_proba(X_scaled)[0] * 100   
            if preds[0] == 0:
                prediction = f"The apartment will NOT be sold (Prob: {round(prob[0],2)}%)"
            else:
                prediction = f"The apartment WILL be sold (Prob: {round(prob[1],2)}%)"
            return render_template(
                "results.html",
                prediction=prediction,
                percentages=[prob[0], prob[1]],
                table=None,
                summary_percentages=None,
                final_recommendation=None
            )
    except Exception as e:
        return render_template("results.html", prediction=f"Error: {e}", percentages=None)
@app.route("/results")
def results_page():
    return render_template("results.html", prediction=None, percentages=None)
@app.route("/contact")
def contact_page():
    return render_template("contact.html")
if __name__ == "__main__":
    app.run(debug=True)
