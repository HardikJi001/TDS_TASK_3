

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


NAME = "Hardik"
R1, R2 = 100, 100          
MY_R3_PREDICTION = 90      

LABELS = ["Low", "Average", "High"]


def get_category(avg):
    if avg >= 80:
        return "High"
    elif avg >= 60:
        return "Average"
    return "Low"



st.set_page_config(page_title="ML Score Predictor", page_icon="📊")
st.title("📊 ML Score Predictor")
st.write(f"**Name:** {NAME}")
st.warning("The models learn from a SYNTHETIC (made-up) dataset. The results do not "
           "guarantee real-world accuracy.")

st.sidebar.header("Synthetic data settings")
n_students = st.sidebar.slider("Number of synthetic students", 200, 3000, 1000, 100)
noise = st.sidebar.slider("Noise (how random each round is)", 0, 30, 15)
st.sidebar.caption("More noise = scores are less predictable from Rounds 1 and 2.")


@st.cache_data
def make_data(n, noise):
    rng = np.random.default_rng(42)
    ability = rng.normal(65, 20, n)                     
    scores = ability[:, None] + rng.normal(0, noise, (n, 5))   
    scores = np.clip(np.round(scores / 10) * 10, 0, 100)       
    skipped = rng.random((n, 5)) < 0.10                  
    scores = np.where(skipped, -50, scores)
    df = pd.DataFrame(scores, columns=["R1", "R2", "R3", "R4", "R5"])
    df["Category"] = df.mean(axis=1).map(get_category)   
    return df


data = make_data(n_students, noise)

data["R1_skipped"] = (data["R1"] == -50).astype(int)   # 1 if Round 1 was not attempted
data["R2_skipped"] = (data["R2"] == -50).astype(int)   # 1 if Round 2 was not attempted
FEATURES = ["R1", "R2", "R1_skipped", "R2_skipped"]
X = data[FEATURES]
y_scores = data[["R3", "R4", "R5"]]
y_category = data["Category"]
X_train, X_test, ys_train, ys_test, yc_train, yc_test = train_test_split(
    X, y_scores, y_category, test_size=0.2, random_state=42)

me = pd.DataFrame({"R1": [R1], "R2": [R2],
                   "R1_skipped": [int(R1 == -50)], "R2_skipped": [int(R2 == -50)]})  


reg_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=4, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42),
}
reg_rows, my_scores = [], {}
for name, model in reg_models.items():
    model.fit(X_train, ys_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(ys_test, pred)
    reg_rows.append({"Model": name,
                     "MAE": mean_absolute_error(ys_test, pred),
                     "MSE": mse,
                     "RMSE": np.sqrt(mse),
                     "R²": r2_score(ys_test, pred)})
    my_scores[name] = np.clip(model.predict(me)[0], -50, 100)   
reg_results = pd.DataFrame(reg_rows).set_index("Model")


clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42),
}
clf_rows, my_category, matrices = [], {}, {}
for name, model in clf_models.items():
    model.fit(X_train, yc_train)
    pred = model.predict(X_test)
    clf_rows.append({"Model": name,
                     "Accuracy": accuracy_score(yc_test, pred),
                     "Precision": precision_score(yc_test, pred, average="macro", zero_division=0),
                     "Recall": recall_score(yc_test, pred, average="macro", zero_division=0),
                     "F1-score": f1_score(yc_test, pred, average="macro", zero_division=0)})
    matrices[name] = pd.DataFrame(confusion_matrix(yc_test, pred, labels=LABELS),
                                  index=[f"Actual {l}" for l in LABELS],
                                  columns=[f"Predicted {l}" for l in LABELS])
    my_category[name] = model.predict(me)[0]
clf_results = pd.DataFrame(clf_rows).set_index("Model")


st.header("My scores")
a, b, c = st.columns(3)
a.metric("Round 1", R1)
b.metric("Round 2", R2)
c.metric("Current average", (R1 + R2) / 2)

st.header("My own Round 3 prediction")
st.metric("My estimate (my own guess, NOT from ML)", MY_R3_PREDICTION)

st.header("ML predictions")
chosen = st.selectbox("Which regression model should make the prediction?", list(reg_models))
p3, p4, p5 = my_scores[chosen]
final_avg = (R1 + R2 + p3 + p4 + p5) / 5

a, b, c = st.columns(3)
a.metric("Round 3", f"{p3:.1f}")
b.metric("Round 4", f"{p4:.1f}")
c.metric("Round 5", f"{p5:.1f}")
a, b = st.columns(2)
a.metric("Predicted final average", f"{final_avg:.1f}")
b.metric("Performance category", get_category(final_avg))

st.write("**Category predicted by each classification model:**")
st.write(", ".join(f"{name}: {cat}" for name, cat in my_category.items()))

st.subheader("Score trend")
trend = pd.DataFrame({"Score": [R1, R2, p3, p4, p5]},
                     index=["Round 1", "Round 2", "Round 3 (ML)", "Round 4 (ML)", "Round 5 (ML)"])
st.line_chart(trend)

st.header("Regression model comparison")
st.dataframe(reg_results.round(3))
st.bar_chart(reg_results[["MAE", "RMSE"]])
st.caption("Lower MAE, MSE and RMSE is better. Higher R² is better.")

st.header("Classification model comparison")
st.dataframe(clf_results.round(3))
st.bar_chart(clf_results)
st.subheader("Confusion matrices")
for name, matrix in matrices.items():
    st.write(f"**{name}**")
    st.dataframe(matrix)

st.header("What-if simulator")
st.info("This is simple arithmetic, not ML. Type possible future scores.")
a, b, c = st.columns(3)
w3 = a.number_input("Round 3", -50, 100, 60, step=10)
w4 = b.number_input("Round 4", -50, 100, 60, step=10)
w5 = c.number_input("Round 5", -50, 100, 60, step=10)
what_if_avg = (R1 + R2 + w3 + w4 + w5) / 5
a, b = st.columns(2)
a.metric("Resulting final average", f"{what_if_avg:.1f}")
b.metric("Category", get_category(what_if_avg))

st.header("About the data and method")
st.markdown(f"""
- **Why synthetic data?** I only have 2 real scores, which is too little to train a model.
  So I made {n_students} fake students. Each has a hidden skill, and every round's score
  is that skill plus random noise (noise = {noise}). Scores are in steps of 10 (0-100),
  and there is a 10% chance a round is skipped (score -50).
- **Features (inputs):** Round 1 and Round 2, plus a 0/1 flag saying whether each was skipped
  (a skipped -50 is not the same as being weak, so the model needs to know).
- **Targets (what is predicted):** Rounds 3, 4, 5 (regression) and the category of the
  5-round average (classification).
- **Train/test split:** 80% of students train the models, 20% test them.
- **No data leakage:** Rounds 3-5 are never used as inputs.
- **Categories:** High = 80 or above, Average = 60 to below 80, Low = below 60.
- **Limits:** results depend on how I made the fake data, so they are practice
  predictions, not guarantees.
""")
