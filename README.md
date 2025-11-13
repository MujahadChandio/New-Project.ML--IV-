# New-Project.ML--IV-
This ML project covers face emotion detection 

📘 Step 1: Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score




 Step 2: Load the Dataset

# Replace with your dataset path
file_path = '/mnt/data/DOC-20251113-WA0020.csv'

df = pd.read_csv(mnt/data/DOC-20251113-WA0020.csv)
print(' Dataset Loaded Successfully!')
print('Shape:', df.shape)
df.head()




 Step 3: Explore the Data

# Basic info
df.info()

# Missing values
print('\nMissing values per column:')
print(df.isna().sum())

# Statistical summary
df.describe()




 Step 4: Identify Features and Target Column

# Assuming the target column is named 'face' or similar
# Replace 'face' with your actual target column name
y = df['face']
X = df.drop(columns=['face'])

# Check class balance
print('\nTarget value counts:')
print(y.value_counts())




 Step 5: Data Preprocessing

# Handle non-numeric features
X = X.select_dtypes(include=[np.number])

# Fill missing values
X = X.fillna(X.mean())

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)




 Step 6: Split the Dataset

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print('Train shape:', X_train.shape)
print('Test shape:', X_test.shape)




 Step 7: Train the Model (Random Forest)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

print(' Model training complete!')




 Step 8: Evaluate the Model

y_pred = model.predict(X_test)

print('Accuracy:', accuracy_score(y_test, y_pred))
print('\nClassification Report:\n', classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()




 Step 9: Make Predictions on New Data

# Example usage:
# new_data = pd.DataFrame([...])
# new_data_scaled = scaler.transform(new_data)
# prediction = model.predict(new_data_scaled)
# print('Prediction:', prediction)




 Step 10: Save the Model for Future Use

import joblib

joblib.dump(model, 'face_detection_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print(' Model and Scaler saved successfully!')
