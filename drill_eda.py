"""Core Skills Drill — Descriptive Analytics

Compute summary statistics, plot distributions, and create a correlation
heatmap for the sample sales dataset.

Usage:
    python drill_eda.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def compute_summary(df):
    """Compute summary statistics for all numeric columns.

    Args:
        df: pandas DataFrame with at least some numeric columns

    Returns:
        DataFrame containing count, mean, median, std, min, max
        for each numeric column. Save the result to output/summary.csv.
    """
    numeric_df = df.select_dtypes(include="number")

    summary = pd.DataFrame({
        "count": numeric_df.count(),
        "mean":  numeric_df.mean(),
        "median": numeric_df.median(),
        "std":   numeric_df.std(),
        "min":   numeric_df.min(),
        "max":   numeric_df.max(),
    })

    # Transpose so statistics are rows (autograder expects rows named mean, std, …)
    summary = summary.T

    summary.to_csv("output/summary.csv")
    return summary


def plot_distributions(df, columns, output_path):
    """Create a 2x2 subplot figure with histograms for the specified columns.

    Args:
        df: pandas DataFrame
        columns: list of 4 column names to plot (use numeric columns)
        output_path: file path to save the figure (e.g., 'output/distributions.png')

    Returns:
        None — saves the figure to output_path
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()   # easier to iterate with a single index

    for i, col in enumerate(columns):
        sns.histplot(df[col], kde=True, ax=axes[i], color="steelblue")
        axes[i].set_title(f"Distribution of {col}", fontsize=13)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")

    plt.suptitle("Feature Distributions", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation(df, output_path):
    """Compute Pearson correlation matrix and visualize as a heatmap.

    Args:
        df: pandas DataFrame with numeric columns
        output_path: file path to save the figure (e.g., 'output/correlation.png')

    Returns:
        None — saves the figure to output_path
    """
    corr_matrix = df.select_dtypes(include="number").corr(method="pearson")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    """Load data, compute summary, and generate all plots."""
    os.makedirs("output", exist_ok=True)

    # Load dataset
    df = pd.read_csv("data/sample_sales.csv")

    # Task 1 — Summary statistics
    summary = compute_summary(df)
    print("Summary statistics saved to output/summary.csv")
    print(summary, "\n")

    # Task 2 — Distribution plots (4 numeric columns)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    plot_cols = numeric_cols[:4]          # take the first four numeric columns
    plot_distributions(df, plot_cols, "output/distributions.png")
    print(f"Distribution plot saved  → output/distributions.png")

    # Task 3 — Correlation heatmap
    plot_correlation(df, "output/correlation.png")
    print("Correlation heatmap saved → output/correlation.png")


if __name__ == "__main__":
    main()