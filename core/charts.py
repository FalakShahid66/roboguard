import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------- Mako colour palette (same colours in every chart) ----------
mako = sns.color_palette("mako", as_cmap=True)
DARK = mako(0.05)     # darkest: used only for grip loss and text accents
BLUE = mako(0.40)     # main colour
TEAL = mako(0.65)     # second colour
MINT = mako(0.85)     # lightest: soft fills
GREY = "#8D99AE"      # light helper colour

plt.rcParams.update({
    "figure.dpi": 120,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.labelcolor": "#444444",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "legend.frameon": False,
    "legend.fontsize": 9,
})


def line_chart(df, column="Temperature_J1"):
    fig, ax = plt.subplots(figsize=(8, 4))
    time = df["Timestamp"]

    # Break the line where the robot was switched off (gap longer than 10 min)
    gap = time.diff() > pd.Timedelta("10min")
    values = df[column].where(~gap)

    # Average inside each session, so it does not mix values across the gap
    session = gap.cumsum()
    smooth = df[column].groupby(session).transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    ).where(~gap)

    ax.plot(time, values, color=GREY, linewidth=0.6, alpha=0.6, label="Raw reading")
    ax.plot(time, smooth, color=BLUE, linewidth=1.8, label="30-second average")

    lost = df[df["grip_lost"] == 1]
    ax.scatter(lost["Timestamp"], lost[column], color=DARK, edgecolors="white",
               linewidths=0.5, s=18, zorder=3, label="Grip lost")

    ax.set_title(column + " over time")
    ax.set_xlabel("Time")
    ax.set_ylabel(column)
    ax.legend(loc="upper left", ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def histogram(df, column="Current_J1"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df[column], bins=40, color=BLUE, edgecolor="white", label=column)
    ax.axvline(df[column].median(), color=DARK, linestyle="--", linewidth=1.8,
               label="Median: " + str(round(df[column].median(), 2)))
    ax.set_title("Distribution of " + column)
    ax.set_xlabel(column)
    ax.set_ylabel("Number of rows")
    ax.legend()
    fig.tight_layout()
    return fig


def box_plot(df, column="Current_J1", show_outliers=True):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.boxplot(
        df[column],
        vert=False,
        showfliers=show_outliers,
        patch_artist=True,
        boxprops={"facecolor": MINT, "edgecolor": BLUE},
        medianprops={"color": DARK, "linewidth": 2},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEAL,
                    "markeredgecolor": "none", "alpha": 0.4},
    )
    ax.set_yticklabels([column])
    ax.set_title("Box plot of " + column)
    ax.set_xlabel("Value")
    ax.set_ylabel("Sensor")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def heatmap(corr):
    fig, ax = plt.subplots(figsize=(8, 7))

    # Show only the lower triangle (the upper half repeats the same numbers)
    hidden = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    data = np.ma.masked_array(corr.values, mask=hidden)

    image = ax.imshow(data, cmap="mako_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.grid(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)

    ax.set_title("Correlation heat-map")
    fig.colorbar(image, ax=ax, label="Correlation", shrink=0.8)
    fig.tight_layout()
    return fig


def bar_chart(df):
    # Percentage of rows with grip loss in each temperature band
    rate = df.groupby("temp_band", observed=True)["grip_lost"].mean() * 100
    overall = df["grip_lost"].mean() * 100

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(rate.index.astype(str), rate.values,
                  color=[mako(0.2), mako(0.5), mako(0.75)],
                  width=0.6, label="Grip loss %")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.axhline(overall, color=DARK, linestyle="--", linewidth=1.5,
               label="Overall: " + str(round(overall, 1)) + "%")

    ax.set_title("Grip loss by temperature band")
    ax.set_xlabel("Temperature band")
    ax.set_ylabel("Grip loss (% of rows)")
    ax.set_ylim(0, rate.max() * 1.2)
    ax.grid(axis="x", visible=False)
    ax.legend()
    fig.tight_layout()
    return fig


def scatter_chart(df, x="Current_J1", y="Current_J2"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ok = df[df["grip_lost"] == 0]
    lost = df[df["grip_lost"] == 1]
    ax.scatter(ok[x], ok[y], s=8, alpha=0.35, color=TEAL, edgecolors="none",
               label="No grip loss")
    ax.scatter(lost[x], lost[y], s=26, color=DARK, edgecolors="white",
               linewidths=0.6, label="Grip lost")
    ax.set_title(y + " vs " + x)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def confusion_chart(cm):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="mako_r")
    ax.grid(False)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No loss", "Grip lost"])
    ax.set_yticklabels(["No loss", "Grip lost"])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    # Write the count inside each box (white on dark boxes, dark on light boxes)
    top = cm.max()
    for i in range(2):
        for j in range(2):
            colour = "white" if cm[i][j] > top / 2 else "#222222"
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    fontsize=16, fontweight="bold", color=colour)

    ax.set_title("Confusion matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig



def importance_chart(importance):
    # Horizontal bars, the most important sensor on top
    data = importance.sort_values()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.barh(data.index, data.values, color=BLUE, height=0.65,
                   label="Importance")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_title("Top features used by the model")
    ax.set_xlabel("Importance (higher = used more)")
    ax.set_ylabel("Sensor")
    ax.set_xlim(0, data.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig