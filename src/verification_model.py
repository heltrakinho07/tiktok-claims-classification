"""TikTok verification status | Logistic regression — independent AI-assisted study.
Run from the repository root; use DATASET_PATH to override the data location.
"""

# Data inspection and features
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.utils import resample
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, classification_report,
                             accuracy_score, balanced_accuracy_score, roc_auc_score,
                             average_precision_score, RocCurveDisplay, PrecisionRecallDisplay)
sns.set_theme(style='whitegrid')

# Data inspection and features
import os
from pathlib import Path
filename = 'tiktok_dataset.csv'
candidates = [Path(os.environ['DATASET_PATH'])] if 'DATASET_PATH' in os.environ else [Path('data') / filename, Path('../data') / filename, Path(filename), Path('upload') / filename]
csv_path = next((p for p in candidates if p.is_file()), None)
if csv_path is None:
    raise FileNotFoundError(f'Place your authorized sample at data/{filename} or set DATASET_PATH.')
data = pd.read_csv(csv_path)
print('Raw dataset dimensions:', data.shape)

# Data inspection and features
data.isna().sum()

# Data inspection and features
data = data.dropna().copy()
print('Shape after removing missing records:', data.shape)

# Data inspection and features
print('Duplicate rows:', data.duplicated().sum())
data = data.drop_duplicates().copy()
assert data['video_id'].is_unique, 'Repeated video IDs must be resolved before splitting.'

# Data inspection and features
sns.boxplot(y=data['video_duration_sec']); plt.title('Video duration'); plt.show()

# Data inspection and features
sns.boxplot(y=data['video_view_count']); plt.title('Video views'); plt.show()

# Data inspection and features
sns.boxplot(y=data['video_like_count']); plt.title('Video likes'); plt.show()

# Data inspection and features
sns.boxplot(y=data['video_comment_count']); plt.title('Video comments'); plt.show()

# Data inspection and features
q1, q3 = data['video_like_count'].quantile([.25,.75])
upper = q3 + 1.5*(q3-q1)
print('Like-count IQR upper fence:', upper)
print('Observations above fence:', (data['video_like_count']>upper).sum())
# High engagement can be legitimate. Retain non-negative counts and use log1p later.
count_cols = ['video_view_count','video_like_count','video_share_count','video_download_count','video_comment_count']
assert (data[count_cols]>=0).all().all(), 'Review negative engagement values before modeling.' 

# Data inspection and features
print(data['verified_status'].value_counts())
print(data['verified_status'].value_counts(normalize=True).mul(100).round(2))

# Data inspection and features
data.assign(text_length=data['video_transcription_text'].str.len()).groupby('verified_status')['text_length'].mean()

# Data inspection and features
data['text_length'] = data['video_transcription_text'].str.len()

# Data inspection and features
plt.figure(figsize=(8,4))
sns.histplot(data=data,x='text_length',hue='verified_status',stat='density',common_norm=False,bins=35,element='step',fill=False)
plt.title('Transcription length by verification status'); plt.show()

# Data inspection and features
corr_cols = ['video_duration_sec','text_length'] + count_cols
data[corr_cols].corr().round(3)

# Data inspection and features
plt.figure(figsize=(9,6))
sns.heatmap(data[corr_cols].corr(),annot=True,fmt='.2f',cmap='vlag',center=0)
plt.title('Correlation heatmap'); plt.tight_layout(); plt.show()

# Stratified holdout and training-only resampling
# Split FIRST, then upsample the minority class only in the training set.
# This prevents copies of the same record from entering both partitions.
train_base, holdout = train_test_split(data, test_size=.2, random_state=42,
                                     stratify=data['verified_status'])
majority = train_base[train_base['verified_status'].eq('not verified')]
minority = train_base[train_base['verified_status'].eq('verified')]
assert len(majority)>0 and len(minority)>0, 'Both outcome classes are required.'
minority_upsampled = resample(minority, replace=True, n_samples=len(majority),random_state=42)
train_balanced = pd.concat([majority,minority_upsampled]).sample(frac=1,random_state=42)
print('Balanced training counts:', train_balanced['verified_status'].value_counts().to_dict())
print('Untouched test counts:', holdout['verified_status'].value_counts().to_dict())
# Continue EDA on original cleaned records, without using resampled row frequencies.

# Stratified holdout and training-only resampling
y = data['verified_status'].copy()
y.value_counts()

# Stratified holdout and training-only resampling
# Select features without looking at held-out relationships.
# Prioritize view count; remove redundant count predictors with |r| > 0.85
# based only on the original training subset.
candidate = ['video_view_count','video_like_count','video_share_count','video_download_count','video_comment_count']
train_log = np.log1p(train_base[candidate])
chosen_counts = []
for col in candidate:
    if not any(abs(train_log[col].corr(train_log[prev])) > .85 for prev in chosen_counts):
        chosen_counts.append(col)
categorical_cols = ['claim_status','author_ban_status']
numeric_cols = ['video_duration_sec','text_length'] + chosen_counts
feature_cols = categorical_cols + numeric_cols
X = data[feature_cols].copy()
for col in chosen_counts:
    X[col] = np.log1p(X[col])
print('Selected features:', feature_cols)

# Stratified holdout and training-only resampling
# The split was created in Task 2a prior to resampling.
# Build feature frames from the exact row indices; duplicates occur only in training.
X_train = X.loc[train_balanced.index].reset_index(drop=True)
y_train = train_balanced['verified_status'].reset_index(drop=True)
X_test = X.loc[holdout.index].reset_index(drop=True)
y_test = holdout['verified_status'].reset_index(drop=True)
assert set(train_base['video_id']).isdisjoint(set(holdout['video_id']))

# Stratified holdout and training-only resampling
print('X_train:',X_train.shape,'y_train:',y_train.shape)
print('X_test:',X_test.shape,'y_test:',y_test.shape)

# Train-only encoding and logistic regression
X_train_categorical = X_train[categorical_cols]

# Train-only encoding and logistic regression
try:
    encoder = OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False)
except TypeError:  # Older scikit-learn releases
    encoder = OneHotEncoder(drop='first',handle_unknown='ignore',sparse=False)

# Train-only encoding and logistic regression
X_train_encoded = encoder.fit_transform(X_train_categorical)

# Train-only encoding and logistic regression
encoded_names = encoder.get_feature_names_out(categorical_cols)
print(encoded_names)

# Train-only encoding and logistic regression
X_train_encoded_df = pd.DataFrame(X_train_encoded,columns=encoded_names)

# Train-only encoding and logistic regression
X_train_final = pd.concat([X_train[numeric_cols].reset_index(drop=True),X_train_encoded_df],axis=1)

# Train-only encoding and logistic regression
outcome_encoder = LabelEncoder()

# Train-only encoding and logistic regression
y_train_final = outcome_encoder.fit_transform(y_train)
print(dict(zip(outcome_encoder.classes_,range(len(outcome_encoder.classes_)))))
y_train_final[:10]

# Train-only encoding and logistic regression
# Scale continuous predictors; retain 0/1 categorical indicator columns.
preprocessor = ColumnTransformer([('numeric',StandardScaler(),numeric_cols)],remainder='passthrough')
model = make_pipeline(preprocessor,LogisticRegression(max_iter=2000,random_state=42))
model.fit(X_train_final,y_train_final)

# Holdout evaluation and coefficient interpretation
X_test_categorical = X_test[categorical_cols]

# Holdout evaluation and coefficient interpretation
X_test_encoded = encoder.transform(X_test_categorical)
X_test_encoded[:5]

# Holdout evaluation and coefficient interpretation
X_test_encoded_df = pd.DataFrame(X_test_encoded,columns=encoded_names)

# Holdout evaluation and coefficient interpretation
X_test_final = pd.concat([X_test[numeric_cols].reset_index(drop=True),X_test_encoded_df],axis=1)

# Holdout evaluation and coefficient interpretation
y_pred = model.predict(X_test_final)
positive_index = list(outcome_encoder.classes_).index('verified')
y_prob = model.predict_proba(X_test_final)[:,positive_index]

# Holdout evaluation and coefficient interpretation
y_test_final = outcome_encoder.transform(y_test)
y_test_final[:20]

# Holdout evaluation and coefficient interpretation
print('Train features and labels:',X_train_final.shape,y_train_final.shape)
print('Test features and labels:', X_test_final.shape,y_test_final.shape)

# Holdout evaluation and coefficient interpretation
cm = confusion_matrix(y_test_final,y_pred,labels=[0,1])
ConfusionMatrixDisplay(cm,display_labels=outcome_encoder.classes_).plot(cmap='Blues',values_format='d')
plt.title('Confusion matrix: original test distribution'); plt.show()

# Holdout evaluation and coefficient interpretation
print(classification_report(y_test_final,y_pred,target_names=outcome_encoder.classes_,zero_division=0))
print(f'Accuracy: {accuracy_score(y_test_final,y_pred):.4f}')
print(f'Balanced accuracy: {balanced_accuracy_score(y_test_final,y_pred):.4f}')
print(f'Majority-class baseline accuracy: {y_test.value_counts(normalize=True).max():.4f}')
print(f'ROC AUC: {roc_auc_score(y_test_final==positive_index,y_prob):.4f}')
print(f'Average precision: {average_precision_score(y_test_final==positive_index,y_prob):.4f}')

# Holdout evaluation and coefficient interpretation
feature_names = numeric_cols + list(encoded_names)
coefficients = pd.DataFrame({'feature':feature_names,
                             'log_odds':model.named_steps['logisticregression'].coef_[0]})
coefficients['odds_ratio'] = np.exp(coefficients['log_odds'])
coefficients.sort_values('log_odds',key=abs,ascending=False)

# Holdout evaluation and coefficient interpretation
fig,axes=plt.subplots(1,2,figsize=(11,4))
RocCurveDisplay.from_predictions(y_test_final==positive_index,y_prob,ax=axes[0])
PrecisionRecallDisplay.from_predictions(y_test_final==positive_index,y_prob,ax=axes[1])
plt.tight_layout(); plt.show()
