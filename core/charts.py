import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ------------------------------------------------- Mako colour palette (same colours in every chart) ----------------------------------------
mako = sns.color_palette("mako", as_cmap=True)
DARK = mako(0.05)     # darkest: used only for grip loss and text accents
BLUE = mako(0.40)     # main colour
TEAL = mako(0.65)     # second colour
MINT = mako(0.85)     # lightest: soft fills
GREY = "#8D99AE"      # light helper colour

plt.rcParams.update({
    # sets the sharpness (dots per inch) of every chart, so a higher number gives a clearer chart when zoomed in or printed.
    "figure.dpi": 120,
    "figure.facecolor": "white", # sets the background colour of every chart to white instead of the default grey
    "axes.facecolor": "white", # sets the background colour of the chart area (inside the axes) to white instead of the default grey
    "axes.edgecolor": "#CCCCCC", # light grey border line around the chart area
    "axes.spines.top": False, # hides the top border line of every chart
    "axes.spines.right": False, # hides the right border line of every chart
    "axes.grid": True, # shows the horizontal grid lines behind the chart
    "grid.color": "#E6E6E6", # light grey grid lines
    "grid.linewidth": 0.8, # thickness of the grid lines
    "axes.axisbelow": True, # makes the grid lines appear behind the chart instead of on top of it
    "axes.titlesize": 13, # size of the chart title text
    "axes.titleweight": "bold", # makes the chart title text bold
    "axes.titlelocation": "left", # aligns the chart title to the left instead of the default centre
    "axes.labelsize": 10, # size of the x-axis and y-axis label text
    "axes.labelcolor": "#444444", # colour of the x-axis and y-axis label text
    "xtick.color": "#444444", # colour of the x-axis tick labels (the numbers along the bottom of the chart)
    "ytick.color": "#444444", # colour of the y-axis tick labels (the numbers along the left side of the chart)
    "legend.frameon": False, # means no box around the legend. The legend text just sits on the chart, which looks cleaner.
    "legend.fontsize": 9, # size of the legend text
})


# ------------------------------------------------------------ Line Chart -----------------------------------------------------------------
def line_chart(df, column="Temperature_J1"):
    fig, ax = plt.subplots(figsize=(8, 4))
    time = df["Timestamp"]

    # Break the line where the robot was switched off (gap longer than 10 min)
    # time is the Timestamp column. .diff() subtracts each time from the one before it,
    #  so you get the time gap between every two rows.
    gap = time.diff() > pd.Timedelta("10min")
    values = df[column].where(~gap)

    # Average inside each session, so it does not mix values across the gap
    # It adds up the values one by one as it goes down the list. True counts as 1 and False counts as 0.
    # gap = marks where the long breaks are
    session = gap.cumsum()
    smooth = df[column].groupby(session).transform(
        # rolling(30) takes the average of the last 30 rows, and
        # min_periods=1 means it will still give an average even if there are fewer than 30 rows at the start of a session.
        lambda s: s.rolling(30, min_periods=1).mean()
    ).where(~gap)

    ax.plot(time, values, color=GREY, linewidth=0.6, alpha=0.6, label="Raw reading")
    ax.plot(time, smooth, color=BLUE, linewidth=1.8, label="30-second average")

    lost = df[df["grip_lost"] == 1]
    ax.scatter(lost["Timestamp"], lost[column], color=DARK, edgecolors="white",
               linewidths=0.5, s=18, zorder=3, label="Grip lost")

    ax.set_title(column + " over time") # sets the title of the chart at the top
    ax.set_xlabel("Time")
    ax.set_ylabel(column)
    ax.legend(loc="upper left", ncol=3) # ncol=3 means the legend items are arranged in 3 columns instead of the default 1 column.
    ax.grid(axis="x", visible=False) # hides the vertical grid lines behind the chart
    fig.autofmt_xdate() # tilts the date labels on the x-axis (bottom) so they do not overlap each other.
    fig.tight_layout() # adjusts the spacing so the titles, labels, and chart do not overlap or get cut off at the edges.
    return fig


# ------------------------------------------------------------ Histogram -----------------------------------------------------------------
def histogram(df, column="Current_J1"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df[column], bins=40, color=BLUE, edgecolor="white", label=column)
    # ax.axvline draws a vertical line on the chart
    ax.axvline(df[column].median(), color=DARK, linestyle="--", linewidth=1.8,
               label="Median: " + str(round(df[column].median(), 2)))
    ax.set_title("Distribution of " + column) # sets the title of the chart at the top
    ax.set_xlabel(column)
    ax.set_ylabel("Number of rows")
    ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ Box Plot -----------------------------------------------------------------
def box_plot(df, column="Current_J1", show_outliers=True):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.boxplot(
        df[column],
        # makes the box plot lie sideways (horizontal) instead of standing up (vertical).
        vert=False,
        # decides if the outlier dots (the extreme values far from the box) are shown or hidden
        showfliers=show_outliers,
        # lets the box be filled with a colour (without it, the box is only an empty outline).
        patch_artist=True,
        # it gives the box a light fill colour (MINT) and a blue border (BLUE).
        boxprops={"facecolor": MINT, "edgecolor": BLUE},
        # sets the style of the median line inside the box
        medianprops={"color": DARK, "linewidth": 2},
        # sets the style of the whiskers (the lines going out from the box to the normal minimum and maximum values)
        whiskerprops={"color": BLUE},
        # sets the style of the caps (the small lines at the end of each whisker)
        capprops={"color": BLUE},
        # sets the style of the outlier dots (the "fliers")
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


# ------------------------------------------------------------ Heat-map -----------------------------------------------------------------
def heatmap(corr):
    fig, ax = plt.subplots(figsize=(8, 7))

    # Show only the lower triangle (the upper half repeats the same numbers)
    # np.triu (triangle upper) keeps only the upper-right triangle of a grid and turns everything else into 0 (or False);
    # with k=1 it starts one step above the diagonal, so the diagonal itself stays visible.
    hidden = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    # np.ma.masked_array takes your data and hides the cells marked True in the mask (here, the upper triangle)
    data = np.ma.masked_array(corr.values, mask=hidden)

    # where vmin=-1 and vmax=1 fix the colour scale from -1 to 1 (the full range of correlation).
    image = ax.imshow(data, cmap="mako_r", vmin=-1, vmax=1) 
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.grid(False)
    for side in ["left", "bottom"]:
        # hides the border line of the chart on that side
        ax.spines[side].set_visible(False)
    # makes the small tick marks on the axes have zero length, so they disappear
    ax.tick_params(length=0)

    ax.set_title("Correlation heat-map")
    fig.colorbar(image, ax=ax, label="Correlation", shrink=0.8)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ Bar Chart -----------------------------------------------------------------
def bar_chart(df):
    # Percentage of rows with grip loss in each temperature band
    rate = df.groupby("temp_band", observed=True)["grip_lost"].mean() * 100
    overall = df["grip_lost"].mean() * 100

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(rate.index.astype(str), rate.values,
                  color=[mako(0.2), mako(0.5), mako(0.75)],
                  width=0.6, label="Grip loss %")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    # ax.axhline draws a horizontal line across the chart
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


# ------------------------------------------------------------ Scatter Chart -----------------------------------------------------------------
def scatter_chart(df, x="Current_J1", y="Current_J2"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ok = df[df["grip_lost"] == 0]
    lost = df[df["grip_lost"] == 1]
    # are the two columns of sensor values for the rows with no grip loss (ok) and the rows with grip loss (lost).
    #  The scatter plot will show these two groups in different colours.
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


# ------------------------------------------------------------ Confusion Chart -----------------------------------------------------------------
# where cm is the 2 x 2 table of counts
def confusion_chart(cm):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="mako_r")
    ax.grid(False)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No loss", "Grip lost"])
    ax.set_yticklabels(["No loss", "Grip lost"])
    ax.tick_params(length=0)
    # gives all four border lines of the chart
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


# ------------------------------------------------------------ Importance Chart -----------------------------------------------------------------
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
