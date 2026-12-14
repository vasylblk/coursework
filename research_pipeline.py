import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
 # завантаження heart_disease_uci.csv
df = pd.read_csv("heart_disease_uci.csv")

print("Розмірність початкового датасету:", df.shape)
print("\nКількість пропусків по стовпцях:\n", df.isnull().sum())

# Видаляємо не клінічні ознаки
df = df.drop(columns=['id', 'dataset'], errors='ignore')
df = df.rename(columns={'thalch': 'thalach'})

df['chol'] = df['chol'].replace(0, np.nan)
df['trestbps'] = df['trestbps'].replace(0, np.nan)

sex_map = {'Female': 0, 'Male': 1}
cp_map = {
    'typical angina': 1,
    'atypical angina': 2,
    'non-anginal': 3,
    'asymptomatic': 4
}
restecg_map = {
    'normal': 0,
    'st-t abnormality': 1,
    'lv hypertrophy': 2
}
slope_map = {
    'upsloping': 1,
    'flat': 2,
    'downsloping': 3
}
thal_map = {
    'normal': 3,
    'fixed defect': 6,
    'reversable defect': 7
}

df['sex'] = df['sex'].map(sex_map)
df['cp'] = df['cp'].map(cp_map)
df['restecg'] = df['restecg'].map(restecg_map)
df['slope'] = df['slope'].map(slope_map)
df['thal'] = df['thal'].map(thal_map)

df['fbs'] = df['fbs'].map({True: 1, False: 0, 'TRUE': 1, 'FALSE': 0})
df['exang'] = df['exang'].map({True: 1, False: 0, 'TRUE': 1, 'FALSE': 0})

df['target'] = (df['num'] > 0).astype(int)
df = df.drop(columns=['num'])

# Заповнення пропусків: медіаною для числових ознак і модою для категоріальних
numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nРозмірність датасету після очищення:", df.shape)
print("Розподіл цільової змінної (0 - здоровий, 1 - хворий):\n", df['target'].value_counts())

# дослідницький аналіз, візуалізація
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(data=df, x='target', hue='target', palette='Set2', legend=False, ax=axes[0])
axes[0].set_title('Розподіл пацієнтів за наявністю ССЗ (0 - ні, 1 - так)')
axes[0].set_xlabel('Наявність захворювання')
axes[0].set_ylabel('Кількість пацієнтів')

sns.histplot(data=df, x='age', hue='target', kde=True, palette='Set2', bins=20, ax=axes[1])
axes[1].set_title('Розподіл віку пацієнтів залежно від діагнозу')
axes[1].set_xlabel('Вік (років)')
axes[1].set_ylabel('Частота')

plt.tight_layout()
plt.savefig('eda_distributions.png', dpi=300)
plt.show()

plt.figure(figsize=(12, 10))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
plt.title('Матриця кореляції клінічних ознак UCI Heart Disease')
plt.tight_layout()
plt.savefig('eda_correlation_matrix.png', dpi=300)
plt.show()

# підготовка даних
feature_order = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]
X = df[feature_order]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# створення і навчання моделі
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "SVM (RBF Kernel)": SVC(kernel='rbf', probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42)
}

results = []
confusion_matrices = {}
roc_data = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "AUC-ROC": round(auc, 4),
        "False Negatives (FN)": fn,
        "False Positives (FP)": fp
    })

    confusion_matrices[name] = cm
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)


results_df = pd.DataFrame(results).sort_values(by=["Recall", "AUC-ROC"], ascending=False)
print("\nТаблиця результатів")
print(results_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, cm) in zip(axes, confusion_matrices.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=['Прогноз: Здоровий (0)', 'Прогноз: Хворий (1)'],
                yticklabels=['Факт: Здоровий (0)', 'Факт: Хворий (1)'])
    ax.set_title(f'Матриця плутанини: {name}')
    ax.set_ylabel('Істинний клас')
    ax.set_xlabel('Прогнозований клас')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300)
plt.show()

plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc:.3f})')

plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Випадкове вгадування (AUC = 0.500)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Порівняння ROC-кривих моделей класифікації')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=300)
plt.show()

# збереження найкращої моделі
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print(f"\nНайкраща модель за критерієм Recall та AUC-ROC: {best_model_name}")

# Зберігаємо зведену таблицю результатів моделей у heart_disease_model.csv
results_df.to_csv("heart_disease_model.csv", index=False, encoding="utf-8-sig")
print("Результати моделей збережено у файл 'heart_disease_model.csv'")

model_artifact = {
    "model_name": best_model_name,
    "model": best_model,
    "scaler": scaler,
    "feature_names": feature_order
}
joblib.dump(model_artifact, 'heart_disease_model.pkl')
print("Модель та скейлер збережено у файл 'heart_disease_model.pkl'")