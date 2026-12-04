# Rooya AI

Rooya AI is a Flask app that classifies an apartment listing as sold or unsold using five features. You can try one listing in a form, or upload a spreadsheet and compare the predictions across a group of properties.

## Run the app

Use Python 3.11 in a virtual environment and run these commands from the repository root. The saved logistic regression model and scaler were created with scikit-learn 1.7.1.

```shell
python -m pip install Flask pandas openpyxl scikit-learn==1.7.1
python app.py
```

Open [the local app](http://127.0.0.1:5000). For a batch, use a CSV or Excel file with the following column names. This fictional row shows the accepted format.

```csv
price,bedrooms,bathrooms,parking,furnishingstatus
5000000,3,2,yes,semi-furnished
```

Parking accepts `yes` or `no`. Furnishing accepts `furnished`, `semi-furnished` or `unfurnished`. The batch page skips incomplete rows and reports the share of the remaining listings in each predicted class. In the single-listing form, the percentage refers to the classifier's estimated probability for that listing.

## Training

[Pro.py](Pro.py) reads [cleaned.xlsx](cleaned.xlsx), encodes the categories and screens features by correlation with the `sold` label. It uses an 80/20 train/test split, fits a standard scaler and trains logistic regression. Running the script prints classification metrics, displays plots and writes the model and scaler used by [app.py](app.py). Install `matplotlib` and `seaborn` as well if you run training.

The project models the label in the supplied dataset. It does not estimate a sale price or how long a listing will stay on the market.
