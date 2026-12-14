"""Part C chart contract: each function returns a matplotlib Figure and never
saves a file. Every title states the finding with its number."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities (closed tickets)."""
    closed = tickets[tickets["resolution_hours"].notna()]
    means = (closed[closed["city"].isin(METROS)]
             .groupby("city")["resolution_hours"].mean()
             .reindex(METROS))
    slowest, fastest = means.idxmax(), means.idxmin()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values, color="#4C72B0")
    for i, v in enumerate(means.values):
        ax.text(i, v + 0.4, f"{v:.1f}", ha="center")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title(f"{slowest} is slowest at {means[slowest]:.1f} h, "
                 f"{fastest} fastest at {means[fastest]:.1f} h")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (closed tickets)."""
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(hours, bins=40, color="#4C72B0", edgecolor="white")
    ax.axvline(hours.median(), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title(f"Right-skewed: median {hours.median():.1f} h, "
                 f"mean {hours.mean():.1f} h")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of the feature table."""
    corr = features.select_dtypes("number").corr()
    churn_corr = corr["churned"].drop("churned")
    top = churn_corr.abs().idxmax()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center",
                    va="center", fontsize=7)
    ax.set_title(f"Churn moves most with {top} (r = {churn_corr[top]:.2f})")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig
