import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------
# 1. Load Dataset
# ----------------------------
try:
    df = pd.read_csv("heart.csv")
    print("Dataset loaded successfully!")
    print(f"Columns: {df.columns.tolist()}")
except FileNotFoundError:
    raise FileNotFoundError("`heart.csv` not found in the current directory.")

# ----------------------------
# 2. Detect Target Column
# ----------------------------
possible_targets = ["HeartDisease", "target", "Target", "Outcome", "output"]
target = next((col for col in possible_targets if col in df.columns), df.columns[-1])
print(f"Detected Target Column: '{target}'")

# Features & Target separation
X = df.drop(columns=[target])
y = df[target]

# ----------------------------
# 3. Explicit Column Categorization
# ----------------------------
# FastingBS (0 or 1) is categorical in standard heart datasets, though loaded as int/float.
# Explicitly specifying categorical vs numeric columns prevents improper scaling/encoding.
explicit_categorical = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]

categorical_cols = [col for col in explicit_categorical if col in X.columns]
numeric_cols = [col for col in X.columns if col not in categorical_cols]

print(f"\nCategorical Columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Numeric Columns ({len(numeric_cols)}): {numeric_cols}")

# ----------------------------
# 4. Build Preprocessing Sub-Pipelines
# ----------------------------
# Numeric: Impute missing values (median) + Scale features
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical: Impute missing values (most frequent) + One-Hot Encode
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

# ----------------------------
# 5. Build Full Model Pipeline
# ----------------------------
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    ))
])

# ----------------------------
# 6. Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# 7. Train & Evaluate
# ----------------------------
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%\n")
print("Detailed Classification Report:")
print(classification_report(y_test, predictions))

# ----------------------------
# 8. Save Artifact
# ----------------------------
joblib.dump(model, "model.pkl")
print("Model pipeline saved successfully as 'model.pkl'")