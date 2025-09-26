import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')
data = pd.read_excel("cleaned.xlsx")
for col in data.columns:
    if col == "furnishingstatus":
        data[col] = data[col].replace({
            "furnished": 2,
            "semi-furnished": 1,
            "unfurnished": 0
        })
    elif data[col].dtype == object:
        data[col] = data[col].replace({"yes": 1, "no": 0})
selected_features = [
    col for col in data.columns
    if col != 'sold' and abs(data['sold'].corr(data[col])) >= 0.4
]
X = data[selected_features]
y = data['sold']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_model = LogisticRegression(
    C=1,
    max_iter=100,
)
log_model.fit(X_train, y_train)
y_pred = log_model.predict(X_test)
y_pred_proba = log_model.predict_proba(X_test)[:, 1]
auc_log = roc_auc_score(y_test, y_pred_proba)
print('Accuracy of Logistic Regression classifier on test set: {:.2f}'.format(log_model.score(X_test, y_test)))
print(f'Logistic Regression AUC: {auc_log:.2f}')
print('Co-efficient of Logistic Regression:', log_model.coef_)
print('Intercept of Logistic Regression model:', log_model.intercept_)
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))
true_value = y_test.iloc[0] if hasattr(y_test, 'iloc') else y_test[0]
predicted_value = y_pred[0]
print('True value for the first test sample:', true_value)
print('Predicted value for the first test sample:', predicted_value)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
confusion_matrix2 = pd.crosstab(y_test, y_pred, rownames=['Actual'], colnames=['Predicted'])
sns.heatmap(confusion_matrix2, annot=True, cmap="Blues", fmt='d')
plt.show()
with open("logistic_model.pkl", "wb") as f:
    pickle.dump(log_model, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
