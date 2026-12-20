import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.base import clone

TARGET = "diabetes"
NUMERIC = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]
CATEGORICAL = ["gender", "smoking_history"]
FEATURES = NUMERIC + CATEGORICAL

def load_dataset(path):
    df = pd.read_csv(path)
    required = set(FEATURES + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df[FEATURES + [TARGET]].copy()
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    return df

def make_preprocessor(selected_features=None):
    selected_features = selected_features or FEATURES
    nums = [c for c in NUMERIC if c in selected_features]
    cats = [c for c in CATEGORICAL if c in selected_features]
    transformers = []
    if nums:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), nums))
    if cats:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cats))
    return ColumnTransformer(transformers, remainder="drop")

def make_models(selected_features=None):
    pre = make_preprocessor(selected_features)
    return {
        "KNN": Pipeline([
            ("preprocess", clone(pre)),
            ("classifier", KNeighborsClassifier(n_neighbors=7, weights="distance"))
        ]),
        "Logistic Regression": Pipeline([
            ("preprocess", clone(pre)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"))
        ])
    }

def evaluate_models(df, sample_size=15000, folds=5):
    # Evaluation is performed on a stratified sample to keep laptop runtimes manageable.
    if len(df) > sample_size:
        # Sample each target class separately so the original class ratio is retained.
        pieces = []
        for label, group in df.groupby(TARGET):
            n = max(1, round(sample_size * len(group) / len(df)))
            pieces.append(group.sample(n=min(n, len(group)), random_state=42))
        sample = pd.concat(pieces).sample(frac=1, random_state=42).reset_index(drop=True)
    else:
        sample = df.copy()
    X, y = sample[FEATURES], sample[TARGET]
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scoring = {"accuracy":"accuracy","precision":"precision","recall":"recall","f1":"f1","roc_auc":"roc_auc"}
    rows = []
    for name, model in make_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise")
        rows.append({"Model":name, **{m.replace("test_","").upper(): float(np.mean(v)) for m,v in scores.items() if m.startswith("test_")}})
    return pd.DataFrame(rows), len(sample)

def train_final_models(df):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    results, fitted = [], {}
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        results.append({
            "Model":name,
            "Accuracy":accuracy_score(y_test,pred),
            "Precision":precision_score(y_test,pred,zero_division=0),
            "Recall":recall_score(y_test,pred,zero_division=0),
            "F1":f1_score(y_test,pred,zero_division=0),
            "ROC-AUC":roc_auc_score(y_test,prob)
        })
        fitted[name] = model
    return pd.DataFrame(results), fitted, (X_test, y_test)

def predict_one(model, values):
    frame = pd.DataFrame([values])[FEATURES]
    prediction = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0,1])
    return prediction, probability
