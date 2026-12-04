import pandas as pd
df = pd.read_csv("mat2.csv")
print(df.shape)

print(df.isna().sum().sum(), "missing values in total")

df = df.drop(columns=["Unnamed: 0"], errors="ignore")
print(df.shape)

print("Duplicated rows:", df.duplicated().sum())
clean_df = df.drop_duplicates()
print(clean_df.shape)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("figures", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("mat2.csv")
print(df.shape)
print(df.head(5))
df.info()

print(df.isna().sum().sum(), "missing values in total")

df = df.drop(columns=["Unnamed: 0"], errors="ignore")
print(df.shape)

print("Duplicated rows:", df.duplicated().sum())
clean_df = df.drop_duplicates()
print(clean_df.shape)

clean_df = clean_df.copy()
numeric_cols = clean_df.select_dtypes(include="number").columns
for col in numeric_cols:
    clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    clean_df[col] = clean_df[col].fillna(clean_df[col].median())

text_cols = clean_df.select_dtypes(exclude="number").columns
for col in text_cols:
    clean_df[col] = clean_df[col].str.strip()
yes_no_cols = [c for c in text_cols if set(clean_df[c].unique()) <= {"yes", "no", "YES", "NO", "Yes", "No"}]
for col in yes_no_cols:
    clean_df[col] = clean_df[col].str.lower()

print(clean_df["sex"].unique(), clean_df["school"].unique(), clean_df["Mjob"].unique())
print(clean_df.isna().sum().sum(), "missing |", clean_df.duplicated().sum(), "duplicates |", clean_df.shape)

clean_df.to_csv("outputs/students_cleaned_section2.csv", index=False)
check = pd.read_csv("outputs/students_cleaned_section2.csv")
print(check.shape)

sns.countplot(data=df, x="sex")
plt.title("Students by Sex")
plt.savefig("figures/04_countplot_sex.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close("all")
print(df["sex"].value_counts())


sns.boxplot(data=df, y="G3")
plt.title("Final Grade (G3): Spread and Outliers")
plt.savefig("figures/05_box_g3.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close("all")
print(df["G3"].describe())


sns.scatterplot(data=df, x="age", y="G3")
plt.title("Age vs Final Grade (G3)")
plt.savefig("figures/06a_scatter_age_g3.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close("all")

sns.scatterplot(data=df, x="G1", y="G3")
plt.title("First-period Grade (G1) vs Final Grade (G3)")
plt.savefig("figures/06b_scatter_g1_g3.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close("all")

cols = ["age", "studytime", "failures", "absences", "G1", "G2", "G3"]
corr = df[cols].corr()
print(corr.round(2))

sns.heatmap(corr, annot=True, cmap="BrBG", vmin=-1, vmax=1)
plt.title("Correlation Matrix")
plt.savefig("figures/07_heatmap_corr.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close("all")


pp = sns.pairplot(df[["age", "studytime", "G3"]])
pp.savefig("figures/08_pairplot.png", dpi=120)
plt.show()
plt.close("all")

df = pd.read_csv("outputs/students_cleaned_section2.csv")
print(df.shape)


df["Grade_Trend"] = df["G2"] - df["G1"]
df["Avg_Grade_G1G2"] = (df["G1"] + df["G2"]) / 2

df["Log_Absences"] = np.log1p(df["absences"])
print(df[["G1", "G2", "Grade_Trend", "Avg_Grade_G1G2", "absences", "Log_Absences"]].head())
print("Skew before:", round(df["absences"].skew(), 2), "| after log1p:", round(df["Log_Absences"].skew(), 2))

df["Age_Group"] = pd.cut(
    df["age"],
    bins=[0, 15, 17, 19, np.inf],
    labels=["15_or_below", "16_17", "18_19", "20_plus"],
    right=True,
)
print(df[["age", "Age_Group"]].head())
print(df["Age_Group"].value_counts().sort_index())
print(df.shape)
df.to_csv("outputs/students_feature_engineered_section3.csv", index=False)


df = df.drop(columns=["Customer ID", "Unnamed: 0"], errors="ignore")


categorical_columns = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic", "Age_Group",
]
cols_before = df.shape[1]
df_encoded = pd.get_dummies(df, columns=categorical_columns, dtype=int)
print("Columns before:", cols_before, "| after encoding:", df_encoded.shape[1])
print(df_encoded.shape)
print(df_encoded.head())
df_encoded.to_csv("outputs/students_encoded_section3.csv", index=False)


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("outputs/students_cleaned_section2.csv")
df = df.dropna(subset=["age", "G3"])

X = df[["age"]]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
print("MAE:", round(mae, 2))
print(pd.DataFrame({"Actual": y_test.values, "Predicted": predictions}).head())


baseline_mae = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))
print("Baseline MAE (always predict the mean):", round(baseline_mae, 2))


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = LinearRegression().fit(X_train, y_train)
print("Test rows:", len(X_test), "| MAE:", round(mean_absolute_error(y_test, model.predict(X_test)), 2))


X2 = df[["G2"]]
X_train, X_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=42)
model2 = LinearRegression().fit(X_train, y_train)
print("MAE using G2:", round(mean_absolute_error(y_test, model2.predict(X_test)), 2))


from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("outputs/students_cleaned_section2.csv")
df = df.dropna(subset=["age", "studytime", "G1", "G2", "G3"])


y = (df["G3"] >= 10).astype(int)
print(y.value_counts().rename({1: "Pass", 0: "Fail"}))

def run_mlp(features, name):
    X = df[features]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    baseline = max(y_test.mean(), 1 - y_test.mean())
    fail_recall = tn / (tn + fp)

    print(f"--- {name}: features = {features}")
    print("Accuracy:", round(accuracy, 3), "| Majority-class baseline:", round(baseline, 3))
    print("Confusion Matrix (rows = actual Fail/Pass, cols = predicted Fail/Pass):")
    print(matrix)
    print("Fail recall (failing students we caught):", f"{tn}/{tn + fp} = {fail_recall:.0%}")

    ConfusionMatrixDisplay(matrix, display_labels=["Fail", "Pass"]).plot(cmap="Blues")
    plt.grid(False)
    plt.title(name)
    plt.savefig(f"figures/09_confusion_matrix_{name.split()[1].lower()}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")

run_mlp(["age", "studytime"], "Model A (age + studytime)")


run_mlp(["age", "studytime", "G1", "G2"], "Model B (age + studytime + G1 + G2)")
