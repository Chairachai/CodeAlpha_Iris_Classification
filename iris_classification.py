"""
CodeAlpha Internship - Task 1: Iris Flower Classification
A polished, end-to-end machine learning showcase for the Iris dataset.
Run: python iris_classification.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path("outputs")
FEATURE_NAMES = [
    "Sepal length (cm)",
    "Sepal width (cm)",
    "Petal length (cm)",
    "Petal width (cm)",
]
SPECIES_COLORS = {
    "setosa": "#ef476f",
    "versicolor": "#06d6a0",
    "virginica": "#7b61ff",
}


def configure_visual_theme() -> None:
    """Apply one consistent botanical theme to every chart."""
    sns.set_theme(style="whitegrid", context="notebook", palette="Set2")
    plt.rcParams.update(
        {
            "figure.facecolor": "#f7f8fc",
            "axes.facecolor": "#ffffff",
            "axes.titleweight": "bold",
            "axes.edgecolor": "#dbe1ea",
            "axes.labelcolor": "#344054",
            "text.color": "#344054",
            "font.family": "DejaVu Sans",
        }
    )


def section(title: str) -> None:
    """Print a clean, easy-to-read console section heading."""
    print(f"\n{'─' * 74}")
    print(f"  {title}")
    print("─" * 74)


def load_dataset() -> tuple[pd.DataFrame, object]:
    """Load the Iris data and attach readable species names."""
    iris = load_iris(as_frame=True)
    frame = iris.frame.copy()
    frame["species"] = frame["target"].map(
        {index: name for index, name in enumerate(iris.target_names)}
    )
    frame.columns = FEATURE_NAMES + ["target", "species"]
    return frame, iris


def show_dataset_summary(frame: pd.DataFrame) -> None:
    """Show concise dataset facts in the terminal."""
    section("BOTANICAL DATASET OVERVIEW")
    print(frame[FEATURE_NAMES + ["species"]].head().to_string(index=False))
    print(f"\nShape: {frame.shape[0]} flowers × {frame.shape[1]} columns")
    print(f"Missing values: {int(frame.isna().sum().sum())}")
    print("\nSpecies distribution:")
    for species, count in frame["species"].value_counts().sort_index().items():
        print(f"  {species:<10} {count:>3} flowers")


def save_exploratory_charts(frame: pd.DataFrame) -> None:
    """Create a coordinated set of exploratory visualizations."""
    section("EXPLORATORY VISUALIZATION")

    pairplot = sns.pairplot(
        frame,
        vars=FEATURE_NAMES,
        hue="species",
        palette=SPECIES_COLORS,
        diag_kind="kde",
        plot_kws={"alpha": 0.72, "edgecolor": "white", "linewidth": 0.45},
        diag_kws={"fill": True, "alpha": 0.55},
    )
    pairplot.figure.suptitle(
        "Iris Morphology — How the Four Measurements Separate Species",
        y=1.025,
        fontsize=16,
        fontweight="bold",
    )
    pairplot.savefig(OUTPUT_DIR / "pairplot.png", dpi=300, bbox_inches="tight")
    plt.close(pairplot.figure)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    counts = frame["species"].value_counts().sort_index()
    axes[0].bar(
        counts.index,
        counts.values,
        color=[SPECIES_COLORS[name] for name in counts.index],
        edgecolor="white",
    )
    axes[0].set_title("Species Balance")
    axes[0].set_xlabel("Species")
    axes[0].set_ylabel("Flower count")
    axes[0].set_ylim(0, max(counts.values) + 12)
    for bar, count in zip(axes[0].patches, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            str(count),
            ha="center",
            fontweight="bold",
        )

    correlation = frame[FEATURE_NAMES].corr()
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="mako",
        square=True,
        linewidths=1,
        linecolor="#ffffff",
        cbar_kws={"shrink": 0.82},
        ax=axes[1],
    )
    axes[1].set_title("Measurement Correlation")
    axes[1].tick_params(axis="x", rotation=35)

    fig.suptitle("Iris Dataset at a Glance", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT_DIR / "dataset_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("  ✓ Saved pairplot.png")
    print("  ✓ Saved dataset_overview.png")


def train_model(frame: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    """Split, scale, and train a logistic-regression pipeline."""
    X = frame[FEATURE_NAMES]
    y = frame["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )
    model.fit(X_train, y_train)

    section("MODEL TRAINING")
    print(f"  Training flowers : {len(X_train)}")
    print(f"  Testing flowers  : {len(X_test)}")
    print("  Algorithm        : StandardScaler + Logistic Regression")

    return model, X_test, y_test


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    iris: object,
) -> float:
    """Evaluate the model and save a presentation-ready confusion matrix."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    section("MODEL PERFORMANCE")
    print(f"  Accuracy: {accuracy:.2%}")
    print("\n" + classification_report(y_test, y_pred, target_names=iris.target_names))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="mako",
        square=True,
        linewidths=1.5,
        linecolor="#ffffff",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted Species", fontweight="bold")
    ax.set_ylabel("Actual Species", fontweight="bold")
    ax.set_title("Iris Classification — Confusion Matrix", pad=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("  ✓ Saved confusion_matrix.png")
    return accuracy


def predict_flower(model: Pipeline, iris: object, measurements: list[float] | None) -> None:
    """Predict a flower and visualize the model's confidence."""
    if measurements is None:
        measurements = [5.1, 3.5, 1.4, 0.2]

    flower = pd.DataFrame([measurements], columns=FEATURE_NAMES)
    predicted_index = int(model.predict(flower)[0])
    predicted_species = str(iris.target_names[predicted_index])
    probabilities = model.predict_proba(flower)[0]

    section("NEW FLOWER PREDICTION")
    for name, value in zip(FEATURE_NAMES, measurements):
        print(f"  {name:<24} {value:.1f}")
    print(f"\n  🌿 Predicted species: {predicted_species.upper()}")
    print(f"  Confidence: {probabilities[predicted_index]:.2%}")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    names = [str(name) for name in iris.target_names]
    bars = ax.barh(names, probabilities * 100, color=[SPECIES_COLORS[name] for name in names])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Model confidence (%)")
    ax.set_title("Botanical Prediction Confidence", pad=12)
    ax.grid(axis="y", visible=False)

    for bar, probability in zip(bars, probabilities):
        ax.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{probability:.1%}",
            va="center",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "prediction_confidence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ Saved prediction_confidence.png")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify an Iris flower from four measurements.")
    parser.add_argument("--sepal-length", type=float, help="Sepal length in centimetres")
    parser.add_argument("--sepal-width", type=float, help="Sepal width in centimetres")
    parser.add_argument("--petal-length", type=float, help="Petal length in centimetres")
    parser.add_argument("--petal-width", type=float, help="Petal width in centimetres")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    configure_visual_theme()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n✦" + "═" * 72 + "✦")
    print("       IRIS SPECIES CLASSIFICATION LAB")
    print("✦" + "═" * 72 + "✦")

    frame, iris = load_dataset()
    show_dataset_summary(frame)
    save_exploratory_charts(frame)

    model, X_test, y_test = train_model(frame)
    evaluate_model(model, X_test, y_test, iris)

    custom_values = [
        args.sepal_length,
        args.sepal_width,
        args.petal_length,
        args.petal_width,
    ]
    if any(value is None for value in custom_values):
        measurements = None
    else:
        measurements = [float(value) for value in custom_values if value is not None]

    predict_flower(model, iris, measurements)

    model_path = OUTPUT_DIR / "iris_classification_model.joblib"
    joblib.dump(model, model_path)

    section("PROJECT COMPLETE")
    print(f"  ✓ Model saved to {model_path}")
    print("  ✓ All charts saved to the 'outputs' folder")


if __name__ == "__main__":
    main()
