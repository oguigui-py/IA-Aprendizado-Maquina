🧠 K-Nearest Neighbors (KNN) and Naive Bayes: Classification and Regression
This repository contains the implementation of a complete Machine Learning pipeline exploring classic Classification and Regression algorithms. The project was developed as part of the Introduction to Artificial Intelligence and Machine Learning course, focusing on practical application with real-world data.

📌 About the Project
The main goal of this notebook is to demonstrate an end-to-end Data Science workflow: from data ingestion and cleaning to the evaluation of predictive models. The project uses three distinct datasets to solve classification and regression problems, applying preprocessing techniques to ensure the integrity of the statistical modeling.

🗂️ Datasets Used
The algorithm was structured to automatically consume and process three public datasets:  

Dataset 1 (Multiresistant Bacteria): Focused on the classification problem, predicting antibiotic resistance based on clinical and phenotypic features.  

Dataset 2 (COVID-19 Bulletins): Used for the classification of categorical public health data.  

Dataset 3 (Water Potability): Applied to the regression problem, aiming to predict continuous numerical values related to water quality.  

⚙️ Architecture and Data Pipeline
The code was designed to be modular and tolerant to messy data, implementing the following steps:

Data Cleaning: Automatic removal of null values (NaN) and discarding irrelevant identification columns for the model (such as ID, Name, Email, and Address).  

Interactive Exploration: Use of the ipywidgets library to create dropdown menus that allow viewing samples and descriptive statistics (histograms and correlations) directly in the notebook without cluttering the code.  

Preprocessing Pipeline: Implementation of the prepare_data_for_ml function that automates data handling:  

Imputation and Scaling: Use of SimpleImputer (median strategy) and StandardScaler for numerical variables.  

Variable Encoding: Application of OneHotEncoder for categorical input variables and LabelEncoder for the target variable.  

🤖 Implemented Models
Classification (Datasets 1 and 2): Training and comparative evaluation between K-Nearest Neighbors (K=5) and Gaussian Naive Bayes models using the Accuracy metric.  

Regression (Dataset 3): Implementation of the KNN Regressor (K=5) evaluated through Mean Squared Error (MSE), accompanied by a graphical visualization comparing Real vs. Predicted values.  

🛠️ Technologies and Libraries
Data Manipulation: pandas, numpy

  
Machine Learning: scikit-learn (KNeighborsClassifier, GaussianNB, KNeighborsRegressor, Pipeline, ColumnTransformer)  

Visualization: matplotlib, seaborn, ipywidgets
