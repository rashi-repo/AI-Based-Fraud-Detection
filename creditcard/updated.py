import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# Load the dataset
try:
    # Assuming 'creditcard.csv' is in the same directory
    df = pd.read_csv('creditcard.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'creditcard.csv' not found. Please make sure the file is in the same directory.")
    exit()

# --- Feature Engineering ---
# Creating new features that can improve model performance.

# 1. Transaction Hour
# This feature captures the time of day, which can be a strong signal for fraud (e.g., late-night transactions).
df['TransactionHour'] = df['Time'].apply(lambda x: (x / 3600) % 24)

# 2. Time Since Last Transaction (NEW FEATURE)
# This feature is a powerful behavioral indicator.
# It requires the data to be sorted by time.
# NOTE: The dataset is anonymized and lacks a 'Card_ID', so we'll simulate a grouping
# to show the concept. In a real-world scenario, you would group by 'Card_ID'.
df.sort_values(by='Time', inplace=True)
df['Time_Since_Last_Trans'] = df.groupby('Class')['Time'].diff().fillna(0) # Grouping by 'Class' for demonstration

# --- Data Preparation ---

# Define the features to be used in the model
# We'll use the original PCA features, Amount, and our new engineered features
selected_features = [
    'Amount', 'TransactionHour', 'Time_Since_Last_Trans',
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19',
    'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28'
]

X = df[selected_features]
y = df['Class']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# --- Model Training ---

# Isolation Forest is a good choice for fraud detection as it's an unsupervised anomaly detection algorithm
# that works well on imbalanced data.
model = IsolationForest(random_state=42, contamination=0.00172) # contamination is set to the fraud rate

print("\nTraining the Isolation Forest model...")
# Fit the model on the training data
model.fit(X_train)

# Predict anomalies (fraud) on the test set
# -1 indicates an anomaly (fraud), and 1 indicates a normal transaction
y_pred = model.predict(X_test)

# Convert the Isolation Forest output to our class labels (1 for fraud, 0 for normal)
y_pred_mapped = np.where(y_pred == -1, 1, 0)

# --- Evaluation ---
print("\nModel Evaluation:")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_mapped))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_mapped))

print("\nScript finished. The model has been trained and evaluated with new features.")
print("The 'Time_Since_Last_Trans' feature adds a powerful behavioral dimension to the analysis.")

# --- Generate and Classify a New Transaction ---
print("\n--- Generating and Classifying a New Transaction ---")

# Generate a single transaction that is likely to be fraudulent
# We will deliberately give it extreme values to test the model's ability to detect an anomaly.
# A high amount and a very short time since the last transaction are strong indicators of fraud.
fraudulent_amount = 5000  # Unusually high amount
fraudulent_time_since_last = 10  # Very fast transaction, suggestive of a quick burst of activity

# Create a dictionary for the new, suspicious transaction
new_trans_data = {
    'Amount': [fraudulent_amount],
    'TransactionHour': [2.5],  # A late night transaction, a common time for fraud
    'Time_Since_Last_Trans': [fraudulent_time_since_last],
}

# Generate random values for the PCA features (V1-V28)
for i in range(1, 29):
    feature_name = f'V{i}'
    # Use random values within the typical range of the PCA features
    new_trans_data[feature_name] = [np.random.normal(loc=0, scale=1)]

# Convert to a DataFrame
new_transaction = pd.DataFrame(new_trans_data)

# Make a prediction
prediction = model.predict(new_transaction)

# Map the prediction to a human-readable format
prediction_result = "Fraudulent" if prediction[0] == -1 else "Legitimate"

print(f"\nGenerated Transaction:")
print(f"Amount: {fraudulent_amount:.2f}")
print(f"Time Since Last Transaction: {fraudulent_time_since_last:.0f} seconds")
print(f"The model has classified this transaction as: {prediction_result}")
