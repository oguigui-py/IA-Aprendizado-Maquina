import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ipywidgets as widgets
from IPython.display import display, clear_output

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, mean_squared_error

print("Libraries loaded successfully!")

#  Dataset loading

# Using standard raw GitHub links to avoid EmptyDataError
url_continuous_dataset_1 = 'https://raw.githubusercontent.com/oguigui-py/IA-Aprendizado-Maquina/main/datasets/Bacteria_dataset_Multiresictance.csv'
url_categorical_dataset = 'https://raw.githubusercontent.com/oguigui-py/IA-Aprendizado-Maquina/main/boletim.csv'
url_continuous_dataset_2 = 'https://raw.githubusercontent.com/oguigui-py/IA-Aprendizado-Maquina/main/datasets/water_potability.csv'

# Reading datasets
df_continuous_1 = pd.read_csv(url_continuous_dataset_1) # Dataset 1 (Bacteria)
df_categorical = pd.read_csv(url_categorical_dataset)   # Dataset 2 (COVID)
df_continuous_2 = pd.read_csv(url_continuous_dataset_2) # Dataset 3 (Water)

BACTERIA_DATASET = 1
COVID_DATASET = 2
WATER_DATASET = 3

print("Datasets load completed!")

#  Basic data cleaning
df_continuous_1 = df_continuous_1.dropna()
df_categorical = df_categorical.dropna()
df_continuous_2 = df_continuous_2.dropna()

'''
Removing useless columns on the first continuous dataset, which is related to bacteria.
'''
df_continuous_1 = df_continuous_1.drop(columns=['ID', 'Name', 'Email', 'Address', 'Collection_Date', 'Notes'], axis=1, errors='ignore')

# Transforming M/F and True/False into numbers.
le = LabelEncoder()
for col in df_continuous_1.columns:
    df_continuous_1[col] = le.fit_transform(df_continuous_1[col].astype(str))

print("Datasets cleaning completed!")

#  Dataset head preview

dropdown = widgets.Dropdown(
    options=[('Dataset 1 (Continuous)', 1), ('Dataset 2 (Categorical)', 2), ('Dataset 3 (Continuous)', 3)],
    value=1,
    description='Dataset:',
)

def visualize_dataset(option):
  clear_output(wait=True)
  if option == 1:
      display(df_continuous_1.head())
  elif option == 2:
      display(df_categorical.head())
  else:
      display(df_continuous_2.head())

response = widgets.interactive(visualize_dataset, option=dropdown)
display(response)

#   Initial exploration
dropdown_exp = widgets.Dropdown(
    options=[('Dataset 1 (Continuous)', 1), ('Dataset 2 (Categorical)', 2), ('Dataset 3 (Continuous)', 3)],
    value=1,
    description='Dataset:',
)

def dropdown_controller(option):
  if option == BACTERIA_DATASET:
    selected_dataframe = df_continuous_1
  elif option == COVID_DATASET:
    selected_dataframe = df_categorical
  else:
    selected_dataframe = df_continuous_2

  print(f"--- Dataset {option} analysis ---")
  print(selected_dataframe.info()) # Showing column types and nulls
  display(selected_dataframe.describe()) # Basic stats

  # Simple chart for correlation and distribution
  numerical_selected_dataframe = selected_dataframe.select_dtypes(include=['number', 'datetime'])

  if not numerical_selected_dataframe.empty:
      numerical_selected_dataframe.hist(figsize=(10, 6))
      plt.tight_layout()
      plt.show()

response_exp = widgets.interactive(dropdown_controller, option=dropdown_exp)
display(response_exp)

#  ML Preprocessing Helper Function

def prepare_data_for_ml(df, task='classification'):
    """
    Automates the split and preprocessing of any dataset.
    """
    X = df.iloc[:, :-1] # Features
    y = df.iloc[:, -1]  # Target

    # Identify column types
    numerical_features = X.select_dtypes(include=np.number).columns
    categorical_features = X.select_dtypes(include='object').columns

    # Pipeline for numeric data
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Pipeline for categorical data
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    X_processed = preprocessor.fit_transform(X)

    # Process target variable based on task
    if task == 'classification':
        label_enc = LabelEncoder()
        y_processed = label_enc.fit_transform(y)
    else: # regression
        y_processed = pd.to_numeric(y, errors='coerce')
        y_processed = y_processed.fillna(y_processed.median()).values

    return train_test_split(X_processed, y_processed, test_size=0.2, random_state=42)

#  Classification: Dataset 1 & 2 (KNN and Naive Bayes)

# --- DATASET 1 (Bacteria) ---
print("--- Classification: Dataset 1 (Bacteria) ---")
X_train1, X_test1, y_train1, y_test1 = prepare_data_for_ml(df_continuous_1, task='classification')

knn1 = KNeighborsClassifier(n_neighbors=5)
knn1.fit(X_train1, y_train1)
print(f"Dataset 1 - KNN Accuracy: {accuracy_score(y_test1, knn1.predict(X_test1)):.2f}")

nb1 = GaussianNB()
nb1.fit(X_train1, y_train1)
print(f"Dataset 1 - Naive Bayes Accuracy: {accuracy_score(y_test1, nb1.predict(X_test1)):.2f}\n")


# --- DATASET 2 (COVID) ---
print("--- Classification: Dataset 2 (COVID) ---")
X_train2, X_test2, y_train2, y_test2 = prepare_data_for_ml(df_categorical, task='classification')

knn2 = KNeighborsClassifier(n_neighbors=5)
knn2.fit(X_train2, y_train2)
print(f"Dataset 2 - KNN Accuracy: {accuracy_score(y_test2, knn2.predict(X_test2)):.2f}")

nb2 = GaussianNB()
nb2.fit(X_train2, y_train2)
print(f"Dataset 2 - Naive Bayes Accuracy: {accuracy_score(y_test2, nb2.predict(X_test2)):.2f}")

#  Regression: Dataset 3 (Water Potability)

print("--- Regression: Dataset 3 (Water Potability) ---")
X_train3, X_test3, y_train3, y_test3 = prepare_data_for_ml(df_continuous_2, task='regression')

# KNN Regressor
knn_reg = KNeighborsRegressor(n_neighbors=5)
knn_reg.fit(X_train3, y_train3)
pred_reg = knn_reg.predict(X_test3)

# Evaluation (Mean Squared Error)
mse = mean_squared_error(y_test3, pred_reg)
print(f"Mean Squared Error (MSE) for KNN Regression: {mse:.2f}")

# Comparison chart: Real vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test3, pred_reg, alpha=0.6, color='blue', label='Predictions')

# Drawing the ideal line (where Prediction = Real Value)
min_val = min(min(y_test3), min(pred_reg))
max_val = max(max(y_test3), max(pred_reg))
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Ideal Fit')

plt.xlabel("Real Values")
plt.ylabel("Predictions")
plt.title("KNN Regression: Real vs Predicted (Dataset 3)")
plt.legend()
plt.grid(True)
plt.show()

