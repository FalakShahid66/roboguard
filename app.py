import matplotlib.pyplot as plt
import streamlit as st

from core import charts
from core.pipeline import (setup_logging, load_data, clean_data, analyze_data,
                           missing_report, train_model, summary_report, to_csv_text)

DEFAULT_FILE = "data/dataset_02052023.xlsx"

st.set_page_config(page_title="RoboGuard", layout="wide")
setup_logging()


# Cached helpers: Streamlit re-runs this file on every click,
# so we remember the slow steps instead of repeating them.
@st.cache_data
def load_default():
    return load_data(DEFAULT_FILE)


@st.cache_data
def get_clean(df):
    return clean_data(df)


@st.cache_data
def get_analysis(df):
    return analyze_data(df)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


st.title("RoboGuard: Robot Arm Health Monitor")

# ---------------- 1. Data ----------------
st.header("1. Data")
uploaded = st.file_uploader(
    "Upload a CSV or XLSX file (or leave empty to use the default dataset)",
    type=["csv", "xlsx"],
)

try:
    raw = load_data(uploaded) if uploaded else load_default()
except ValueError as e:
    st.error("Could not load the file: " + str(e))
    st.stop()

clean = get_clean(raw)
analysis = get_analysis(clean)

st.write("Preview of the raw data:")
st.dataframe(raw.head(20))

st.subheader("Missing-value report (before cleaning)")
st.write(missing_report(raw))
st.success("After cleaning: " + str(len(clean)) + " rows and 0 missing values.")

# ---------------- 2. Charts ----------------
st.header("2. Charts")
sensors = list(analysis["describe"].columns)

col1, col2, col3 = st.columns(3)
sensor = col1.selectbox("Choose a sensor", sensors, index=sensors.index("Current_J1"))
sensor_y = col2.selectbox("Second sensor (scatter plot)", sensors, index=sensors.index("Current_J2"))
show_outliers = col3.checkbox("Show outliers in box plot", value=True)

left, right = st.columns(2)
with left:
    show(charts.line_chart(clean, sensor))
    show(charts.box_plot(clean, sensor, show_outliers))
    show(charts.bar_chart(clean))
with right:
    show(charts.histogram(clean, sensor))
    show(charts.scatter_chart(clean, sensor, sensor_y))
    show(charts.heatmap(analysis["correlation"]))


# ---------------- 3. Model ----------------
st.header("3. Model: predict grip loss")
c1, c2, c3 = st.columns(3)
test_size = c1.slider("Test-set size", 0.1, 0.4, 0.2, step=0.05)
n_trees = c2.slider("Number of trees", 20, 300, 100, step=20)
use_scaling = c3.checkbox("Use scaling", value=True)

if st.button("Train model"):
    with st.spinner("Training..."):
        st.session_state["model"] = train_model(clean, test_size, n_trees, use_scaling)

if "model" in st.session_state:
    model = st.session_state["model"]
    m = model["metrics"]

    st.subheader("Results")
    st.table({
        "Metric": list(m.keys()),
        "Value": [round(v, 3) for v in m.values()],
    })
    st.info(
        "Grip loss is rare, so accuracy is misleading. "
        "Compare it with the baseline accuracy and look at recall and F1."
    )

    a, b = st.columns(2)
    with a:
        show(charts.confusion_chart(model["confusion"]))
    with b:
        show(charts.importance_chart(model["importance"]))

    # ---------------- 4. Export ----------------
    st.header("4. Export")
    st.download_button("Download cleaned CSV", to_csv_text(clean),
                       file_name="cleaned_data.csv", mime="text/csv")
    st.download_button("Download summary report", summary_report(clean, model),
                       file_name="summary_report.txt")