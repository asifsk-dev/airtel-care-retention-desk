import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> plt.Figure:
    closed = tickets[tickets["resolution_hours"].notna()]
    metro = closed[closed["city"].isin(METRO_CITIES)]
    city_means = metro.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    slowest_city = city_means.idxmax()
    fastest_city = city_means.idxmin()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(city_means.index, city_means.values, color="#4C72B0")

    for i, value in enumerate(city_means.values):
        ax.text(i, value + 0.4, f"{value:.1f}", ha="center")

    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title(
        f"{slowest_city} is slowest at {city_means[slowest_city]:.1f} h, "
        f"{fastest_city} fastest at {city_means[fastest_city]:.1f} h"
    )
    fig.tight_layout()

    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> plt.Figure:
    hours = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(hours, bins=40, color="#4C72B0", edgecolor="white")
    ax.axvline(hours.median(), color="black", linestyle="--", linewidth=1)

    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title(f"Right-skewed: median {hours.median():.1f} h, mean {hours.mean():.1f} h")
    fig.tight_layout()

    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> plt.Figure:
    corr = features.select_dtypes("number").corr()
    churn_corr = corr["churned"].drop("churned")
    top_feature = churn_corr.abs().idxmax()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)

    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)

    ax.set_title(f"Churn moves most with {top_feature} (r = {churn_corr[top_feature]:.2f})")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    return fig
