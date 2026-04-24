import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Load the dataset
df = pd.read_csv("data/data.csv") 
# Display the first few rows of the dataset
df.head()

df.info()
df.describe()

#checking for class imbalance
sns.countplot(x='Bankrupt?', data=df)

# Check missing values
df.isnull().sum()

# Fill if needed
df = df.fillna(df.median())

X = df.drop(columns=['Bankrupt?'])
y = df['Bankrupt?']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# Re-evaluate the model
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Save the trained model and scaler
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save feature names
with open("models/features.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

model_ridge = LogisticRegression(penalty='l2', max_iter=1000, class_weight='balanced')
model_ridge.fit(X_train_scaled, y_train)

model_lasso = LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000, class_weight='balanced')
model_lasso.fit(X_train_scaled, y_train)

pickle.dump(model_ridge, open("models/ridge.pkl", "wb"))
pickle.dump(model_lasso, open("models/lasso.pkl", "wb"))

# Save Ridge
with open("models/ridge.pkl", "wb") as f:
    pickle.dump(model_ridge, f)

# Save Lasso
with open("models/lasso.pkl", "wb") as f:
    pickle.dump(model_lasso, f)