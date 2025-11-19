# Import necessary libraries
import pandas as pd
from google.colab import drive
drive.mount('/content/drive')

file_path = '/content/drive/My Drive/Dataset/Career_Switch_Prediction_Dataset.csv'

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score

# Load data
ds = pd.read_csv(file_path)

# Initial data exploration
print(f"Shape: {ds.shape}")
print("\nMissing Values:\n", ds.isnull().sum())
print(ds.dtypes)

#numerical features
numerical_data = ds.select_dtypes(include='number')
numerical_features=numerical_data.columns.tolist()

print(f'There are {len(numerical_features)} numerical features:', '\n')
print(numerical_features)

#categoricalfeatures
categorical_data=ds.select_dtypes(include= 'object')
categorical_features=categorical_data.columns.tolist()

print(f'\nThere are {len(categorical_features)} categorical features:', '\n')
print(categorical_features)

#DESCRIPTIVE ANALYSIS

print(f'\n numerical data {numerical_data.describe().T}')
print(f'\n categorical data {categorical_data.describe().T}')

print(f'\n variance of numerical data {numerical_data.var()}')

print(f'\nskewness: {numerical_data.skew()}')

numerical_data.hist(figsize=(12,12),bins=20)
plt.show()

print(f'\nNumber of unique data: {numerical_data.nunique()}')

# unique values counts
unique_counts=categorical_data.nunique()
print(unique_counts)

for col in categorical_features:
    plt.title(f'Distribution of {col}')
    categorical_data[col].value_counts().sort_index().plot(kind='bar', rot=0, xlabel=col,ylabel='count')
    plt.show()

from sklearn.preprocessing import LabelEncoder
import numpy as np

# Create a copy of your dataset
ds_encoded = ds.copy()

# Encode all categorical columns
label_encoders = {}
for column in ds.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    ds_encoded[column] = le.fit_transform(ds[column].astype(str))
    label_encoders[column] = le

# Calculate correlation matrix
correlation_matrix = ds_encoded.corr()
print(correlation_matrix)

# Plot heatmap
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(15, 12))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()

# Select only numerical columns for boxplot analysis
numeric_cols = ds.select_dtypes(include=['int64', 'float64']).columns

# Set up the figure
plt.figure(figsize=(20, 30))

# Plot boxplots for each numerical feature including the target variable 'OUTCOME'
for i, col in enumerate(numeric_cols, 1):
    plt.subplot(len(numeric_cols), 1, i)
    sns.boxplot(x=ds[col], color='skyblue')
    plt.title(f'Boxplot of {col}', fontsize=12)
    plt.tight_layout()

plt.show()

temp_data = numerical_data.copy()
temp_data['OUTCOME'] = ds['will_change_career']

# Compute correlation using different methods
corr1 = temp_data.corr(method='pearson')[['OUTCOME']].sort_values(by='OUTCOME', ascending=False)
corr2 = temp_data.corr(method='spearman')[['OUTCOME']].sort_values(by='OUTCOME', ascending=False)
corr3 = temp_data.corr(method='kendall')[['OUTCOME']].sort_values(by='OUTCOME', ascending=False)

# Create subplots
fig, ax = plt.subplots(1, 3, figsize=(18, 6))

# Set titles
ax[0].set_title('Pearson method')
ax[1].set_title('Spearman method')
ax[2].set_title('Kendall method')

# Generate heatmaps
sns.heatmap(corr1, ax=ax[0], annot=True, cmap='coolwarm', vmin=-1, vmax=1)
sns.heatmap(corr2, ax=ax[1], annot=True, cmap='coolwarm', vmin=-1, vmax=1)
sns.heatmap(corr3, ax=ax[2], annot=True, cmap='coolwarm', vmin=-1, vmax=1)

plt.tight_layout()
plt.show()

# Drop gender column
ds = ds.drop('gender', axis=1)

# Fill categorical nulls
categorical_nulls = ['company_size', 'major_discipline', 'enrolled_university', 'company_type']
for col in categorical_nulls:
    ds[col] = ds[col].fillna('Unknown')

# Handle education_level and last_new_job
imputer = SimpleImputer(strategy='most_frequent')
ds[['education_level', 'last_new_job']] = imputer.fit_transform(ds[['education_level', 'last_new_job']])

# Convert experience
def convert_experience(x):
    if x == '<1':
        return 0
    elif x == '>20':
        return 21
    elif pd.isnull(x):
        return None
    else:
        try:
            return int(x)
        except:
            return None

ds['experience'] = ds['experience'].apply(convert_experience)
imputer = SimpleImputer(strategy='median')
ds['experience'] = imputer.fit_transform(ds[['experience']]).ravel()

# Encode categorical variables
le = LabelEncoder()

# Relevant experience encoding
ds['relevent_experience'] = le.fit_transform(ds['relevent_experience'])

# Apply One-Hot Encoding to nominal categorical columns
categorical_cols = ['city', 'education_level', 'enrolled_university',
                   'major_discipline', 'company_type']
encoder = OneHotEncoder(sparse_output=False, drop='first')  # drop='first' avoids multicollinearity

encoded_array = encoder.fit_transform(ds[categorical_cols])
encoded_ds = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out(categorical_cols))

ds = pd.concat([ds.drop(columns=categorical_cols), encoded_ds], axis=1)

# Company size encoding
ds['company_size'] = ds['company_size'].replace('Oct-49', 'unknown')
company_size_mapping = {
    '<10': 0, '10-49': 1, '50-99': 2, '100-500': 3,
    '500-999': 4, '1000-4999': 5, '5000-9999': 6, '10000+': 7,
    'Unknown': 8
}
ds['company_size'] = ds['company_size'].map(company_size_mapping)

# Last new job encoding
last_new_job_mapping = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '>4': 5}
ds['last_new_job'] = ds['last_new_job'].map(last_new_job_mapping)

# Prepare features and target
X = ds.drop(['will_change_career', "company_size", "city_development_index"], axis=1)
y = ds['will_change_career']

#correlation
corr_matrix = ds.corr()
target_corr = corr_matrix['will_change_career'].drop('will_change_career')
print(target_corr)
print("\nTop 15 positively correlated features with 'will_change_career':")
print(target_corr.head(15))

print("\nTop 15 negatively correlated features with 'will_change_career':")
print(target_corr.tail(15))

#bar_chart
plt.figure(figsize=(12, 6))
target_corr.abs().sort_values(ascending=False).head(20).plot(kind='bar')
plt.title("Top 20 Features Correlated with 'will_change_career'")
plt.ylabel("Absolute Correlation")
plt.grid(True)
plt.tight_layout()
plt.show()

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Scale features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Print class distribution
print("\nClass Distribution:")
print(y.value_counts(normalize=True))

#KNN
knn = KNeighborsClassifier(n_neighbors=5)

# Train on scaled data
knn.fit(X_train_scaled, y_train)

# Predict on test data
y_pred_knn = knn.predict(X_test_scaled)

# Accuracy
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))

# Classification Report
print("Classification Report (KNN):")
print(classification_report(y_test, y_pred_knn))

#Neural Network

mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)
mlp.fit(X_train_scaled, y_train)
y_pred_mlp = mlp.predict(X_test_scaled)

# Classification report

report_mlp = classification_report(y_test, y_pred_mlp, output_dict=True)
print("Classification Report (Neural Network")
print(classification_report(y_test, y_pred_mlp))

#imbalanced
ds['will_change_career'].value_counts().plot(kind='bar')

#logistic Regression

# Initialize logistic regression
lr = LogisticRegression(max_iter=1000, random_state=42)

# Train with scaled data
print("\nLogistic Regression (Training):")
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
print("Test Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Classification Report:")
print(classification_report(y_test, y_pred_lr))

# Cross-validation on balanced data
cv_scores_lr = cross_val_score(lr, X_train_scaled, y_train, cv=5)
print("Cross-validation scores (LR):", cv_scores_lr)
print("Average CV score:", cv_scores_lr.mean())

# Compare with previous models

print("\nComparison of Models:")
print("Logistic Regression accuracy:", accuracy_score(y_test, y_pred_lr))
print("KNN accuracy:", accuracy_score(y_test, y_pred_knn))
print("Neural Network accuracy:", accuracy_score(y_test, y_pred_mlp))

# Get classification reports as dictionaries

report_lr = classification_report(y_test, y_pred_lr, output_dict=True)
report_mlp = classification_report(y_test, y_pred_mlp, output_dict=True)
report_knn = classification_report(y_test, y_pred_knn, output_dict=True)

# Extract precision, recall, f1-score for class '1' (will change career)

metrics_lr = report_lr['1']
metrics_mlp = report_mlp["1"]
metrics_knn = report_knn['1']

# Create summary DataFrame
summary_ds = pd.DataFrame({
    'Model': ['Logistic Regression', 'Neural Network', 'KNN'],
    'Precision': [ metrics_lr['precision'],metrics_mlp['precision'], metrics_knn['precision']],
    'Recall': [metrics_lr['recall'],metrics_mlp['recall'], metrics_knn['recall']],
    'F1-score': [ metrics_lr['f1-score'], metrics_mlp['f1-score'], metrics_knn['f1-score']]
})

# Round for readability
summary_ds = summary_ds.round(3)

print("\nData Performance (Class 1 - Will Change Career):")
print(summary_ds)

# Logistic Regression
y_probs_lr = lr.predict_proba(X_test_scaled)[:, 1]

#Neural Network

y_probs_mlp = mlp.predict_proba(X_test_scaled)[:, 1]

#KNN

y_probs_knn = knn.predict_proba(X_test_scaled)[:, 1]

#ROC

# Logistic Regression ROC
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_probs_lr)
roc_auc_lr = auc(fpr_lr, tpr_lr)

#Neural Network ROC

fpr_mlp, tpr_mlp, _ = roc_curve(y_test, y_probs_mlp)
roc_auc_mlp = auc(fpr_mlp, tpr_mlp)

#KNN ROC

fpr_knn, tpr_knn, _ = roc_curve(y_test, y_probs_knn)
roc_auc_knn = auc(fpr_knn, tpr_knn)

# Plot ROC curves for all models
plt.figure(figsize=(8, 6))

# Logistic Regression
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {roc_auc_lr:.2f})")

#Neural Network

plt.plot(fpr_mlp, tpr_mlp, label=f"Neural Network (AUC = {roc_auc_mlp:.2f})")

#KNN

plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {roc_auc_knn:.2f})")

# Random guess line
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')

# Final plot settings
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Naive Bayes, KNN, Logistic Regression")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

#bar chart showcasing accuracy of all models

accuracy_knn = accuracy_score(y_test, y_pred_knn)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
accuracy_mlp = accuracy_score(y_test, y_pred_mlp)

# Create a DataFrame for bar plot
accuracy_df = pd.DataFrame({
    'Model': ['KNN', 'Logistic Regression', 'Neural Network'],
    'Accuracy': [accuracy_knn, accuracy_lr, accuracy_mlp]
})

# Plot bar chart
plt.figure(figsize=(8, 5))
sns.barplot(x='Model', y='Accuracy', data=accuracy_df, palette='Set2')
plt.ylim(0, 1)
plt.title('Prediction Accuracy of Models')
plt.ylabel('Accuracy')
plt.xlabel('Model')
plt.grid(axis='y')
plt.show()

#Confusion Matrix

models = {
    "KNN": y_pred_knn,
    "Logistic Regression": y_pred_lr,
    "Neural Network": y_pred_mlp
}

# Plot confusion matrices
for model_name, y_pred in models.items():
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.grid(False)
    plt.show()
# Print AUC Scores
print("\nAUC Scores:")
print(f"Logistic Regression AUC: {roc_auc_lr:.3f}")
print(f"Neural Network AUC: {roc_auc_mlp:.3f}")
print(f"KNN AUC: {roc_auc_knn:.3f}")