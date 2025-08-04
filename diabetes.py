import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Load dataset
df = pd.read_csv('diabetes_prediction_india.csv')

# 2. Encode categorical columns
cat_cols = [
    'Gender','Family_History','Physical_Activity','Diet_Type',
    'Smoking_Status','Alcohol_Intake','Stress_Level','Hypertension',
    'Urban_Rural','Health_Insurance','Regular_Checkups',
    'Medication_For_Chronic_Conditions','Polycystic_Ovary_Syndrome',
    'Thyroid_Condition','Diabetes_Status'
]
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# 3. Split into features & target
X = df.drop('Diabetes_Status', axis=1)
y = df['Diabetes_Status']

# 4. Scale numeric features
num_cols = X.select_dtypes(include=['int64','float64']).columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 6. Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Predict & evaluate
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Confusion matrix heatmap
labels = ['0', '1']
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted Class')
plt.ylabel('True Class')
plt.title('Confusion Matrix Heatmap for Diabetes Prediction Model')
plt.tight_layout()
plt.show()

# 9. Bar chart: which group is more affected
class_counts = df['Diabetes_Status'].value_counts().sort_index()
plt.figure(figsize=(6, 4))
class_counts.plot(kind='bar', color=['skyblue', 'salmon'])
plt.xticks(ticks=[0,1], labels=['Non-Diabetic (0)', 'Diabetic (1)'], rotation=0)
plt.ylabel('Count')
plt.title('Count of Diabetes Status Classes')
plt.tight_layout()
plt.show()
