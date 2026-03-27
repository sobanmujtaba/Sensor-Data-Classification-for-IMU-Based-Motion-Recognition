# enhanced_sensor_classification_dark.py
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# -----------------------------
# GLOBAL OBSIDIAN STYLING
# -----------------------------
DARK_BG = '#14161B'
TEXT_COLOR = '#D3D3D3'
GRID_COLOR = '#2A2E35'
CYBER_PALETTE = ["#E69138", "#5D8AA8", "#2ECC71", "#E74C3C"]

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor": DARK_BG,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linestyle": '--',
    "grid.linewidth": 0.5,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "font.family": "monospace",
    "legend.facecolor": DARK_BG,
    "legend.edgecolor": GRID_COLOR,
    "savefig.facecolor": DARK_BG,
})

cyber_cmap = sns.diverging_palette(220, 30, as_cmap=True)

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv('data/LAICA_HAR_DATASET.csv')  # replace with your CSV path
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

axes = ['Ax1', 'Ay1', 'Az1']

# -----------------------------
# 2. Data Preprocessing
# -----------------------------
df[axes] = df[axes].rolling(window=3, min_periods=1).mean()
df_std = df.copy()
df_std[axes] = StandardScaler().fit_transform(df_std[axes])

# Create folder for saved plots
os.makedirs('plots', exist_ok=True)

# -----------------------------
# 3. EDA Plots
# -----------------------------
plt.figure(figsize=(12, 5))
for i, axis in enumerate(axes):
    sns.kdeplot(df_std[axis], label=axis, color=CYBER_PALETTE[i % len(CYBER_PALETTE)], lw=2)
plt.title('DISTRIBUTION OF ACCELEROMETER AXES', pad=20, fontsize=14)
plt.xlabel('Standardized Value')
plt.ylabel('Density')
plt.legend()
plt.savefig('plots/eda_distribution.png', dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df_std[axes].corr(), annot=True, cmap=cyber_cmap, center=0,
            linewidths=1, linecolor='black', cbar_kws={'label': 'Correlation'})
plt.title('CORRELATION MATRIX', pad=20, fontsize=14)
plt.savefig('plots/eda_correlation.png', dpi=300)
plt.close()

# -----------------------------
# 4. Windowing & Feature Extraction
# -----------------------------
WINDOW_SIZE = 128
STEP_SIZE = 64
windows, labels = [], []

for start in range(0, len(df) - WINDOW_SIZE, STEP_SIZE):
    segment = df.iloc[start:start + WINDOW_SIZE]
    windows.append(segment)
    labels.append(segment['target'].mode()[0])

def extract_features(window):
    feat = []
    for axis in axes:
        d = window[axis].values
        # Time-domain features
        feat.extend([d.mean(), d.std(), d.max(), d.min(), np.sqrt(np.mean(d**2)), skew(d), kurtosis(d)])
        # Frequency-domain features
        fft_vals = np.abs(rfft(d))
        fft_freqs = rfftfreq(len(d), d=1/50)  # assuming 50 Hz sampling
        dominant_freq = fft_freqs[np.argmax(fft_vals)]
        spectral_energy = np.sum(fft_vals**2)/len(fft_vals)
        feat.extend([dominant_freq, spectral_energy])
    return feat

X = np.array([extract_features(w) for w in windows])
y = np.array(labels)

# -----------------------------
# 5. Train-Test Split & Scaling
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 6. SVM Classifier
# -----------------------------
svm_params = {'C':[0.1,1,10], 'gamma':['scale','auto']}
svm_clf = GridSearchCV(SVC(kernel='rbf'), svm_params, cv=3, n_jobs=-1, verbose=1)
svm_clf.fit(X_train, y_train)
y_pred_svm = svm_clf.predict(X_test)

print("=== SVM RESULTS ===")
print("Best Params:", svm_clf.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# -----------------------------
# 7. Random Forest Classifier
# -----------------------------
rf_clf = RandomForestClassifier(n_estimators=200, random_state=42)
rf_clf.fit(X_train, y_train)
y_pred_rf = rf_clf.predict(X_test)

print("=== RANDOM FOREST RESULTS ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# Feature Importance Plot
importances = rf_clf.feature_importances_
plt.figure(figsize=(12, 5))
sns.barplot(x=np.arange(len(importances)), y=importances, color=CYBER_PALETTE[2], edgecolor=TEXT_COLOR)
plt.title('RANDOM FOREST FEATURE IMPORTANCE', pad=20, fontsize=14)
plt.xlabel('Feature Index')
plt.ylabel('Importance')
plt.savefig('plots/rf_feature_importance.png', dpi=300)
plt.close()

# Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap="magma", cbar=False)
plt.title('CONFUSION MATRIX', pad=20, fontsize=14)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/confusion_matrix.png', dpi=300)
plt.close()