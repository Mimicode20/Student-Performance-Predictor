import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

np.random.seed(42)

# ---------- 1. LOAD DATA ----------
df = pd.read_csv('student-por.csv', quotechar='"')

# ---------- 2. PREPROCESSING ----------
data = df.copy()

binary_maps = {
    'school': {'GP': 0, 'MS': 1},
    'sex': {'F': 0, 'M': 1},
    'address': {'U': 0, 'R': 1},
    'famsize': {'LE3': 0, 'GT3': 1},
    'Pstatus': {'T': 0, 'A': 1},
    'schoolsup': {'no': 0, 'yes': 1},
    'famsup': {'no': 0, 'yes': 1},
    'paid': {'no': 0, 'yes': 1},
    'activities': {'no': 0, 'yes': 1},
    'nursery': {'no': 0, 'yes': 1},
    'higher': {'no': 0, 'yes': 1},
    'internet': {'no': 0, 'yes': 1},
    'romantic': {'no': 0, 'yes': 1},
}
for col, mapping in binary_maps.items():
    data[col] = data[col].map(mapping)

multi_cat_cols = ['Mjob', 'Fjob', 'reason', 'guardian']
multi_cat_options = {c: sorted(df[c].unique().tolist()) for c in multi_cat_cols}

data = pd.get_dummies(data, columns=multi_cat_cols, drop_first=True)
bool_cols = data.select_dtypes(include='bool').columns
data[bool_cols] = data[bool_cols].astype(int)

# ---------- 3. SPLIT ----------
X = data.drop(columns=['G3'])
y = data['G3']
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

# ---------- 4. SCALING ----------
scaler = StandardScaler()
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

X_train_scaled = X_train.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])

# ---------- 5. TRAIN FINAL MODEL (Linear Regression - best performer) ----------
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

# ---------- 6. SAVE EVERYTHING NEEDED FOR DEPLOYMENT ----------
joblib.dump(lr, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')

artifact = {
    'feature_columns': X.columns.tolist(),   # exact column order model expects
    'numeric_columns': num_cols,             # columns that need scaling
    'binary_maps': binary_maps,              # how to encode binary yes/no fields
    'multi_cat_cols': multi_cat_cols,         # columns needing one-hot encoding
    'multi_cat_options': multi_cat_options,   # valid category values for dropdowns
    'dummy_columns': [c for c in X.columns if any(c.startswith(m + '_') for m in multi_cat_cols)],
}
joblib.dump(artifact, 'artifact.pkl')

print("Saved model.pkl, scaler.pkl, artifact.pkl")
print("Model coefficients count:", len(lr.coef_))
print("Feature columns:", len(artifact['feature_columns']))

# Quick sanity check: predict on first test row
X_test_scaled = X_test.copy()
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])
sample_pred = lr.predict(X_test_scaled.iloc[[0]])
print("Sanity check prediction:", sample_pred[0], " actual:", y_test.iloc[0])
