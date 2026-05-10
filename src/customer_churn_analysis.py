"""
Customer Churn Prediction and Retention Dashboard

This script creates a realistic customer churn dataset, performs EDA,
trains a churn prediction model, and exports a dashboard PNG.

Run:
    python src/customer_churn_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def money(value: float) -> str:
    return f"${value:,.0f}"


def percent(value: float) -> str:
    return f"{value:.1%}"


def create_churn_dataset(seed: int = 42, n_customers: int = 3500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.27, 0.18],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No internet"],
        size=n_customers,
        p=[0.46, 0.39, 0.15],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=n_customers,
        p=[0.35, 0.25, 0.24, 0.16],
    )
    tenure = rng.integers(1, 73, size=n_customers)
    monthly_charges = rng.normal(65, 24, size=n_customers).clip(18, 120)
    support_calls = rng.poisson(1.2, size=n_customers)
    paperless_billing = rng.choice(["Yes", "No"], size=n_customers, p=[0.62, 0.38])

    risk = (
        -1.6
        + (contract == "Month-to-month") * 1.25
        + (contract == "Two year") * -0.85
        + (internet_service == "Fiber optic") * 0.50
        + (payment_method == "Electronic check") * 0.55
        + (tenure < 12) * 0.75
        + (monthly_charges > 80) * 0.45
        + (support_calls >= 3) * 0.65
        + (paperless_billing == "Yes") * 0.15
    )
    churn_probability = 1 / (1 + np.exp(-risk))
    churn = rng.binomial(1, churn_probability)

    df = pd.DataFrame(
        {
            "CustomerID": [f"CUST{idx:05d}" for idx in range(1, n_customers + 1)],
            "Gender": rng.choice(["Female", "Male"], size=n_customers),
            "SeniorCitizen": rng.choice(["Yes", "No"], size=n_customers, p=[0.18, 0.82]),
            "Partner": rng.choice(["Yes", "No"], size=n_customers, p=[0.48, 0.52]),
            "Dependents": rng.choice(["Yes", "No"], size=n_customers, p=[0.31, 0.69]),
            "Tenure": tenure,
            "TenureGroup": pd.cut(
                tenure,
                bins=[0, 6, 12, 24, 48, 72],
                labels=["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"],
            ).astype(str),
            "PhoneService": rng.choice(["Yes", "No"], size=n_customers, p=[0.9, 0.1]),
            "InternetService": internet_service,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges.round(2),
            "TotalCharges": (monthly_charges * tenure + rng.normal(0, 120, size=n_customers)).clip(20).round(2),
            "SupportCalls": support_calls,
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )
    return df


def train_model(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    features = [
        "Gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "Tenure",
        "PhoneService",
        "InternetService",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "SupportCalls",
    ]
    target = (df["Churn"] == "Yes").astype(int)
    x = df[features]

    categorical_features = x.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_features = x.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )
    model = RandomForestClassifier(n_estimators=240, random_state=42, min_samples_leaf=8)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )
    pipeline.fit(x_train, y_train)

    prediction = pipeline.predict(x_test)
    probability = pipeline.predict_proba(x_test)[:, 1]
    accuracy = accuracy_score(y_test, prediction)
    auc = roc_auc_score(y_test, probability)

    scored = df.copy()
    scored["ChurnProbability"] = pipeline.predict_proba(x)[:, 1]
    scored["RiskSegment"] = pd.cut(
        scored["ChurnProbability"],
        bins=[0, 0.35, 0.65, 1],
        labels=["Low Risk", "Medium Risk", "High Risk"],
        include_lowest=True,
    ).astype(str)

    encoded_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    feature_importance = (
        pd.DataFrame({"Feature": encoded_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(10)
    )
    feature_importance["Feature"] = (
        feature_importance["Feature"]
        .str.replace("cat__", "", regex=False)
        .str.replace("num__", "", regex=False)
        .str.replace("_", " ", regex=False)
    )

    return scored, feature_importance, accuracy, auc


def add_card(fig, position, title, value, subtitle, accent):
    ax = fig.add_axes(position)
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.018,rounding_size=0.035",
            transform=ax.transAxes,
            facecolor="#111827",
            edgecolor="#273449",
            linewidth=1.4,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.06, 0.73),
            0.16,
            0.055,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            transform=ax.transAxes,
            facecolor=accent,
            edgecolor="none",
            alpha=0.95,
        )
    )
    ax.text(0.07, 0.49, value, transform=ax.transAxes, fontsize=24, color="#F8FAFC", fontweight="bold")
    ax.text(0.07, 0.28, title, transform=ax.transAxes, fontsize=10.5, color="#CBD5E1", fontweight="bold")
    ax.text(0.07, 0.12, subtitle, transform=ax.transAxes, fontsize=8.8, color="#94A3B8")


def add_panel(fig, position, title):
    panel = fig.add_axes(position)
    panel.set_axis_off()
    panel.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            transform=panel.transAxes,
            facecolor="#111827",
            edgecolor="#273449",
            linewidth=1.4,
        )
    )
    panel.text(0.04, 0.91, title, transform=panel.transAxes, fontsize=12.5, fontweight="bold", color="#F8FAFC")
    x, y, w, h = position
    panel.plot([0.04, 0.16], [0.84, 0.84], transform=panel.transAxes, color="#22D3EE", linewidth=3)
    return fig.add_axes((x + 0.055 * w, y + 0.14 * h, w * 0.88, h * 0.68))


def create_dashboard(df: pd.DataFrame, feature_importance: pd.DataFrame, accuracy: float, auc: float) -> None:
    total_customers = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    churn_rate = churned / total_customers
    avg_monthly = df["MonthlyCharges"].mean()
    high_risk = int((df["RiskSegment"] == "High Risk").sum())

    contract_churn = (
        df.assign(ChurnFlag=(df["Churn"] == "Yes").astype(int))
        .groupby("Contract", as_index=False)["ChurnFlag"]
        .mean()
        .sort_values("ChurnFlag", ascending=True)
    )
    tenure_churn = (
        df.assign(ChurnFlag=(df["Churn"] == "Yes").astype(int))
        .groupby("TenureGroup", as_index=False)["ChurnFlag"]
        .mean()
    )
    payment_churn = (
        df.assign(ChurnFlag=(df["Churn"] == "Yes").astype(int))
        .groupby("PaymentMethod", as_index=False)["ChurnFlag"]
        .mean()
        .sort_values("ChurnFlag", ascending=True)
    )
    risk_counts = df["RiskSegment"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"]).fillna(0)

    fig = plt.figure(figsize=(18, 10.2), facecolor="#07111F")
    fig.text(0.035, 0.955, "Customer Churn Prediction Dashboard", fontsize=25, fontweight="bold", color="#F8FAFC")
    fig.text(
        0.036,
        0.925,
        "Retention intelligence view of churn rate, risk segments, churn drivers, and customer behavior",
        fontsize=11,
        color="#94A3B8",
    )
    fig.text(
        0.82,
        0.94,
        f"Model AUC: {auc:.2f}",
        fontsize=11,
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0891B2", edgecolor="none"),
    )

    add_card(fig, (0.035, 0.765, 0.215, 0.12), "Total Customers", f"{total_customers:,}", "Active customer base", "#22D3EE")
    add_card(fig, (0.270, 0.765, 0.215, 0.12), "Churned Customers", f"{churned:,}", "Customers who left", "#FB7185")
    add_card(fig, (0.505, 0.765, 0.215, 0.12), "Churn Rate", percent(churn_rate), "Overall customer churn", "#FBBF24")
    add_card(fig, (0.740, 0.765, 0.225, 0.12), "High-Risk Customers", f"{high_risk:,}", f"Avg monthly: {money(avg_monthly)}", "#A78BFA")

    ax1 = add_panel(fig, (0.035, 0.425, 0.455, 0.285), "Churn Rate by Contract Type")
    ax1.set_facecolor("#111827")
    ax1.barh(contract_churn["Contract"], contract_churn["ChurnFlag"], color=["#22D3EE", "#FBBF24", "#FB7185"])
    ax1.xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax1.grid(axis="x", alpha=0.14, color="#CBD5E1")
    ax1.tick_params(labelsize=9, colors="#CBD5E1")
    for spine in ax1.spines.values():
        spine.set_visible(False)

    ax2 = add_panel(fig, (0.515, 0.425, 0.45, 0.285), "Churn Rate by Tenure Group")
    ax2.set_facecolor("#111827")
    ax2.plot(tenure_churn["TenureGroup"], tenure_churn["ChurnFlag"], color="#22D3EE", linewidth=3, marker="o")
    ax2.fill_between(range(len(tenure_churn)), tenure_churn["ChurnFlag"], color="#22D3EE", alpha=0.18)
    ax2.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax2.tick_params(axis="x", labelrotation=20, labelsize=8, colors="#CBD5E1")
    ax2.tick_params(axis="y", colors="#CBD5E1")
    ax2.grid(axis="y", alpha=0.14, color="#CBD5E1")
    for spine in ax2.spines.values():
        spine.set_visible(False)

    ax3 = add_panel(fig, (0.035, 0.095, 0.29, 0.265), "Customer Risk Segments")
    ax3.set_facecolor("#111827")
    colors = ["#22C55E", "#FBBF24", "#FB7185"]
    wedges, _, autotexts = ax3.pie(
        risk_counts.values,
        labels=None,
        autopct="%1.0f%%",
        startangle=120,
        colors=colors,
        textprops={"fontsize": 9, "color": "white", "fontweight": "bold"},
    )
    ax3.legend(wedges, risk_counts.index, loc="center left", bbox_to_anchor=(0.86, 0.5), fontsize=8, frameon=False, labelcolor="#CBD5E1")

    ax4 = add_panel(fig, (0.355, 0.095, 0.29, 0.265), "Churn by Payment Method")
    ax4.set_facecolor("#111827")
    ax4.bar(payment_churn["PaymentMethod"], payment_churn["ChurnFlag"], color="#A78BFA")
    ax4.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax4.tick_params(axis="x", labelrotation=25, labelsize=8, colors="#CBD5E1")
    ax4.tick_params(axis="y", colors="#CBD5E1")
    ax4.grid(axis="y", alpha=0.14, color="#CBD5E1")
    for spine in ax4.spines.values():
        spine.set_visible(False)

    ax5 = add_panel(fig, (0.675, 0.095, 0.29, 0.265), "Top Churn Drivers")
    ax5.set_facecolor("#111827")
    drivers = feature_importance.sort_values("Importance", ascending=True)
    ax5.barh(drivers["Feature"], drivers["Importance"], color="#22D3EE")
    ax5.tick_params(axis="both", labelsize=8, colors="#CBD5E1")
    ax5.grid(axis="x", alpha=0.14, color="#CBD5E1")
    for spine in ax5.spines.values():
        spine.set_visible(False)

    fig.text(
        0.035,
        0.035,
        "Recommendations: prioritize high-risk month-to-month customers, improve early-tenure onboarding, and offer retention incentives before renewal.",
        fontsize=10.5,
        color="#CBD5E1",
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.savefig(OUTPUT_DIR / "customer_churn_dashboard.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = create_churn_dataset()
    scored, feature_importance, accuracy, auc = train_model(df)

    scored.to_csv(OUTPUT_DIR / "customer_churn_scored.csv", index=False)
    feature_importance.to_csv(OUTPUT_DIR / "churn_feature_importance.csv", index=False)
    create_dashboard(scored, feature_importance, accuracy, auc)

    print("Customer churn project complete.")
    print(f"Model accuracy: {accuracy:.3f}")
    print(f"Model AUC: {auc:.3f}")
    print("Dashboard saved to outputs/customer_churn_dashboard.png")


if __name__ == "__main__":
    main()
