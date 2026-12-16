

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
MY_R3_PREDICTION = 100


LABELS = ["Low", "Average", "High"]


BG, CARD, TEXT, MUTED, GRID = "#0F172A", "#1E293B", "#E2E8F0", "#94A3B8", "#334155"
TEAL, VIOLET, AMBER, SKY = "#14B8A6", "#A78BFA", "#F59E0B", "#38BDF8"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD, "text.color": TEXT,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "grid.color": GRID, "legend.facecolor": CARD,
    "legend.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12})

CSS = f"""
<style>
.stApp {{ background: {BG}; color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: {BG}; }}
[data-testid="stSidebar"] {{ background: {CARD}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label {{ color: {TEXT}; }}
[data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
.hero {{ font-size: 2.6rem; font-weight: 800; line-height: 1.1;
    background: linear-gradient(90deg, {TEAL}, {VIOLET});
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {GRID};
    border-radius: 14px; padding: 14px 18px; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
[data-testid="stMetricValue"] {{ color: {TEAL}; font-weight: 700; }}
.mine {{ background: {CARD}; border: 2px solid {AMBER}; border-radius: 14px;
    padding: 16px 22px; display: inline-block; min-width: 320px; }}
.mine .lbl {{ color: {MUTED}; font-size: 0.9rem; }}
.mine .val {{ color: {AMBER}; font-size: 2.4rem; font-weight: 800; }}
h2 {{ border-left: 5px solid {TEAL}; padding-left: 12px !important; }}
</style>
"""


def get_category(avg):
    if avg >= 80:
        return "High"
    elif avg >= 60:
        return "Average"
    return "Low"


st.set_page_config(page_title="ML Score Predictor", page_icon="📊")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero">ML Score Prediction App</div>', unsafe_allow_html=True)
st.caption("Round 3 Challenge · individual prediction app (not a leaderboard)")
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


data["R1_skipped"] = (data["R1"] == -50).astype(int)
data["R2_skipped"] = (data["R2"] == -50).astype(int)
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


st.header(f"👤 {NAME}")
a, b, c = st.columns(3)
a.metric("Round 1", R1)
b.metric("Round 2", R2)
c.metric("Current average", (R1 + R2) / 2)


st.header("🎯 My Round 3 prediction")
st.markdown(f'<div class="mine"><div class="lbl">My predicted Round 3 score (my own choice)</div>'
            f'<div class="val">{MY_R3_PREDICTION}</div></div>', unsafe_allow_html=True)
st.caption("This is my personal guess. It is separate from the ML outputs below.")


st.header("🤖 ML predictions")
chosen = st.selectbox("Which regression model should make the prediction?", list(reg_models))
p3, p4, p5 = my_scores[chosen]
final_avg = (R1 + R2 + p3 + p4 + p5) / 5
typical_error = reg_results.loc[chosen, "RMSE"]

a, b, c, d, e = st.columns(5)
a.metric("Round 3", f"{p3:.1f}")
b.metric("Round 4", f"{p4:.1f}")
c.metric("Round 5", f"{p5:.1f}")
d.metric("Predicted final average", f"{final_avg:.1f}")
e.metric("Performance category", get_category(final_avg))
st.caption(f"Typical error of {chosen} on the test data: about ±{typical_error:.0f} points.")

st.subheader("Category predicted by each classification model")
st.dataframe(pd.DataFrame(my_category, index=["Category"]), width="stretch")


st.header("📊 Charts")
st.subheader("Predicted score trend")
fig, ax = plt.subplots(figsize=(10, 5))
xs = [2, 3, 4, 5]
line = [R2, p3, p4, p5]
low = np.clip(np.array(line) - typical_error, -50, 100)
high = np.clip(np.array(line) + typical_error, -50, 100)
ax.fill_between(xs, low, high, color=TEAL, alpha=0.12, label="Typical error band")
ax.plot(xs, line, "o--", color=TEAL, linewidth=2.2, label=f"{chosen} (predicted)")
ax.plot([1, 2], [R1, R2], "o-", color="white", linewidth=2.8, label="Actual")
ax.scatter([3], [MY_R3_PREDICTION], marker="*", s=300, color=AMBER,
           edgecolor="black", zorder=5, label="My R3 prediction")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xticklabels(["R1", "R2", "R3", "R4", "R5"])
ax.set_ylabel("Score")
ax.grid(alpha=0.4)
ax.legend(loc="lower left", fontsize=10)
st.pyplot(fig)


st.header("📉 Regression model comparison")
st.dataframe(reg_results.round(3), width="stretch")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
reg_results[["MAE", "RMSE"]].plot.bar(ax=axes[0], rot=0, color=[TEAL, VIOLET], width=0.75)
axes[0].set_title("Error (lower is better)")
reg_results[["R²"]].plot.bar(ax=axes[1], rot=0, color=[AMBER], width=0.5, legend=False)
axes[1].set_title("R² (higher is better)")
for ax in axes:
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel("")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=10, color=TEXT)
plt.tight_layout()
st.pyplot(fig)
st.caption("MAE, MSE and RMSE are errors in score points. R² is the share of variation explained.")

st.header("🏷️ Classification model comparison")
st.dataframe(clf_results.round(3), width="stretch")
fig, ax = plt.subplots(figsize=(10, 5))
clf_results.plot.bar(ax=ax, rot=0, color=[TEAL, VIOLET, AMBER, SKY], width=0.8)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.2f", fontsize=9, color=TEXT, padding=2)
ax.set_ylim(0, 1.1)
ax.grid(axis="y", alpha=0.4)
ax.set_axisbelow(True)
ax.set_xlabel("")
ax.legend(fontsize=10, ncol=4, loc="lower center")
st.pyplot(fig)

st.subheader("Confusion matrices")
cols = st.columns(len(matrices))
for col, (name, matrix) in zip(cols, matrices.items()):
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.imshow(matrix.values, cmap=LinearSegmentedColormap.from_list("t", [CARD, TEAL]))
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(name, fontsize=10)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, matrix.values[i, j], ha="center", va="center",
                    color="white", fontweight="bold")
    col.pyplot(fig)


st.header("🧪 What-if simulator")
st.info("This is simple arithmetic, not ML. Type possible future scores.")
a, b, c = st.columns(3)
w3 = a.number_input("Round 3", -50, 100, 60, step=10)
w4 = b.number_input("Round 4", -50, 100, 60, step=10)
w5 = c.number_input("Round 5", -50, 100, 60, step=10)
what_if_avg = (R1 + R2 + w3 + w4 + w5) / 5
a, b = st.columns(2)
a.metric("Resulting final average", f"{what_if_avg:.1f}")
b.metric("Category", get_category(what_if_avg))


st.header("ℹ️ Data Understanding and Logic(By HArdik)")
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
