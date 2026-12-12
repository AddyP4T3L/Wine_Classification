import os
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. CREATE PROJECT FOLDERS
# ------------------------------------------------------------

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("       WINE QUALITY CLASSIFICATION PROJECT")
print("=" * 65)


# ------------------------------------------------------------
# 2. DOWNLOAD DATASET
# ------------------------------------------------------------

red_url = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/wine-quality/"
    "winequality-red.csv"
)

white_url = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/wine-quality/"
    "winequality-white.csv"
)

red_file = "data/winequality-red.csv"
white_file = "data/winequality-white.csv"

if not os.path.exists(red_file):
    print("\nDownloading red wine dataset...")
    urllib.request.urlretrieve(red_url, red_file)

if not os.path.exists(white_file):
    print("Downloading white wine dataset...")
    urllib.request.urlretrieve(white_url, white_file)

print("Dataset downloaded successfully!")


# ------------------------------------------------------------
# 3. LOAD AND COMBINE DATASETS
# ------------------------------------------------------------

red_wine = pd.read_csv(red_file, sep=";")
white_wine = pd.read_csv(white_file, sep=";")

red_wine["wine_type"] = "red"
white_wine["wine_type"] = "white"

df = pd.concat(
    [red_wine, white_wine],
    ignore_index=True
)

print("\nDataset loaded successfully!")

print("\nDataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())


# ------------------------------------------------------------
# 4. DATA CLEANING
# ------------------------------------------------------------

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

print("\nDataset shape after removing duplicates:")
print(df.shape)


# ------------------------------------------------------------
# 5. CREATE QUALITY CATEGORIES
# ------------------------------------------------------------

def classify_quality(score):
    if score <= 4:
        return "Low"
    elif score <= 6:
        return "Medium"
    else:
        return "High"


df["quality_category"] = df["quality"].apply(
    classify_quality
)

print("\nQuality category distribution:")
print(df["quality_category"].value_counts())

df.to_csv(
    "outputs/wine_quality_processed.csv",
    index=False
)


# ------------------------------------------------------------
# 6. VISUALIZE QUALITY DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="quality",
    hue="wine_type"
)

plt.title("Distribution of Wine Quality Scores")
plt.xlabel("Quality Score")
plt.ylabel("Number of Samples")
plt.tight_layout()

plt.savefig("outputs/quality_distribution.png")
plt.show()


# ------------------------------------------------------------
# 7. VISUALIZE QUALITY CATEGORIES
# ------------------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="quality_category",
    order=["Low", "Medium", "High"]
)

plt.title("Wine Quality Categories")
plt.xlabel("Quality Category")
plt.ylabel("Number of Samples")
plt.tight_layout()

plt.savefig("outputs/quality_categories.png")
plt.show()


# ------------------------------------------------------------
# 8. CORRELATION HEATMAP
# ------------------------------------------------------------

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12, 9))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Heatmap of Wine Features")
plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")
plt.show()


# ------------------------------------------------------------
# 9. FEATURE DISTRIBUTION ANALYSIS
# ------------------------------------------------------------

features_to_plot = [
    "alcohol",
    "volatile acidity",
    "residual sugar",
    "density"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for feature, ax in zip(
    features_to_plot,
    axes.flatten()
):
    sns.histplot(
        data=df,
        x=feature,
        hue="quality_category",
        element="step",
        stat="density",
        common_norm=False,
        ax=ax
    )

    ax.set_title(f"Distribution of {feature}")

plt.tight_layout()

plt.savefig("outputs/feature_distributions.png")
plt.show()


# ------------------------------------------------------------
# 10. PREPARE FEATURES AND TARGET
# ------------------------------------------------------------

# Original quality score is excluded from the input features
# because it is used to generate the target categories.

feature_columns = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

X = df[feature_columns + ["wine_type"]].copy()

# Convert wine_type into numerical indicator columns
X = pd.get_dummies(
    X,
    columns=["wine_type"],
    dtype=int
)

y = df["quality_category"]

print("\nFeatures used for classification:")
print(X.columns.tolist())

print("\nTarget classes:")
print(y.unique())


# ------------------------------------------------------------
# 11. SPLIT DATASET INTO TRAINING AND TESTING SETS
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ------------------------------------------------------------
# 12. DEFINE MACHINE LEARNING MODELS
# ------------------------------------------------------------

models = {
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=7
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=2.0,
            class_weight="balanced"
        ))
    ])
}


# ------------------------------------------------------------
# 13. TRAIN AND EVALUATE MODELS
# ------------------------------------------------------------

results = []
trained_models = {}

class_labels = ["Low", "Medium", "High"]

for name, model in models.items():

    print("\n" + "=" * 55)
    print("Training model:", name)
    print("=" * 55)

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    trained_models[name] = model

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")
    print(f"Macro-F1 Score: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=class_labels,
            zero_division=0
        )
    )

    # Generate confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_labels
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"outputs/confusion_matrix_{filename}.png"
    )

    plt.show()


# ------------------------------------------------------------
# 14. COMPARE MODEL PERFORMANCE
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n" + "=" * 65)
print("             MODEL PERFORMANCE COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro F1": "{:.4f}".format
        }
    )
)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# ------------------------------------------------------------
# 15. VISUALIZE MODEL COMPARISON
# ------------------------------------------------------------

comparison_df = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Macro F1"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=comparison_df,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Comparison of Machine Learning Models")
plt.ylim(0, 1)
plt.ylabel("Score")
plt.tight_layout()

plt.savefig("outputs/model_comparison.png")
plt.show()


# ------------------------------------------------------------
# 16. FEATURE IMPORTANCE USING RANDOM FOREST
# ------------------------------------------------------------

rf_model = trained_models["Random Forest"]

importances = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(importances.head(10))

importances.to_csv(
    "outputs/feature_importance.csv",
    header=["Importance"]
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=importances.head(10).values,
    y=importances.head(10).index
)

plt.title("Top 10 Features for Wine Quality Classification")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig("outputs/feature_importance.png")
plt.show()


# ------------------------------------------------------------
# 17. SAVE THE BEST MODEL
# ------------------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    {
        "model": best_model,
        "columns": X.columns.tolist(),
        "model_name": best_model_name
    },
    "models/best_wine_quality_model.joblib"
)

print("\nBest model based on Macro-F1:", best_model_name)

print("Model saved successfully!")


# ------------------------------------------------------------
# 18. SAMPLE WINE QUALITY PREDICTION
# ------------------------------------------------------------

sample = pd.DataFrame([{
    "fixed acidity": 7.0,
    "volatile acidity": 0.27,
    "citric acid": 0.36,
    "residual sugar": 20.7,
    "chlorides": 0.045,
    "free sulfur dioxide": 45.0,
    "total sulfur dioxide": 170.0,
    "density": 1.0010,
    "pH": 3.0,
    "sulphates": 0.45,
    "alcohol": 8.8,
    "wine_type": "white"
}])

sample = pd.get_dummies(
    sample,
    columns=["wine_type"],
    dtype=int
)

# Match training columns exactly
sample = sample.reindex(
    columns=X.columns,
    fill_value=0
)

prediction = best_model.predict(sample)[0]

print("\n" + "=" * 65)
print("               SAMPLE PREDICTION")
print("=" * 65)

print("Wine type: White")
print("Predicted quality category:", prediction)

print("\nNote: The example uses illustrative measurements.")
print("This prediction is a demonstration, not a verified")
print("assessment of a real wine sample.")


# ------------------------------------------------------------
# 19. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("              PROJECT EXECUTION COMPLETED")
print("=" * 65)

print("\nGenerated files are available in:")
print("  data/    - Downloaded datasets")
print("  outputs/ - Graphs, metrics, and processed data")
print("  models/  - Saved machine learning model")

print("\nThank you!")