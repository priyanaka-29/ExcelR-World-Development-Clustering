import streamlit as st
import pandas as pd
import numpy as np
import joblib


# PAGE CONFIGURATION


st.set_page_config(
    page_title="World Development Clustering",
    page_icon="",
    layout="wide"
)

st.title(" World Development Clustering")
st.write("DBSCAN-based country clustering application")


# FILE NAMES

EXCEL_FILE = "World_development_mesurement (2).xlsx"
MODEL_FILE = "dbscan_model.pkl"
SCALER_FILE = "scaler.pkl"
FEATURE_FILE = "feature_names.pkl"



# LOAD MODEL FILES

@st.cache_resource
def load_models():

    dbscan_model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    feature_names = joblib.load(FEATURE_FILE)

    return dbscan_model, scaler, feature_names


try:

    dbscan_model, scaler, feature_names = load_models()

except Exception as e:

    st.error("Unable to load saved model files.")
    st.error(str(e))
    st.stop()


# LOAD DATASET

@st.cache_data
def load_data():

    return pd.read_excel(EXCEL_FILE)


try:

    df = load_data()

except FileNotFoundError:

    st.error(
        f"Excel file not found: {EXCEL_FILE}. "
        "Please keep the Excel file in the same folder as app.py."
    )

    st.stop()

except Exception as e:

    st.error("Unable to read the Excel file.")
    st.error(str(e))
    st.stop()


# COUNTRY COLUMN

if "Country" not in df.columns:

    st.error("Country column was not found in the dataset.")
    st.stop()


# DBSCAN INFORMATION

cluster_labels = dbscan_model.labels_

number_of_clusters = len(
    set(cluster_labels) - {-1}
)

noise_count = int(
    np.sum(cluster_labels == -1)
)


# CLUSTER RECORD COUNTS

cluster_record_counts = {}

for cluster in sorted(set(cluster_labels)):

    if cluster != -1:

        cluster_record_counts[int(cluster)] = int(
            np.sum(cluster_labels == cluster)
        )


# CLUSTER COUNTRY INFORMATION

cluster_countries = {}

for cluster in sorted(set(cluster_labels)):

    if cluster == -1:
        continue

    countries = []

    for i, label in enumerate(cluster_labels):

        if label == cluster:

            country = df.iloc[i]["Country"]

            if pd.notna(country):

                country = str(country)

                if country not in countries:

                    countries.append(country)

    cluster_countries[int(cluster)] = countries


# SIDEBAR - MODEL INFORMATION

st.sidebar.header(" Model Information")

st.sidebar.write("**Model:** DBSCAN")

st.sidebar.write(
    f"**Number of features:** {len(feature_names)}"
)

st.sidebar.write(
    f"**EPS:** {dbscan_model.eps}"
)

st.sidebar.write(
    f"**Minimum samples:** {dbscan_model.min_samples}"
)

st.sidebar.write(
    f"**Number of clusters:** {number_of_clusters}"
)


# SIDEBAR - CLUSTER INFORMATION

st.sidebar.header(" Cluster Information")

st.sidebar.write(
    f"DBSCAN identified **{number_of_clusters} clusters**. "
    "The information below shows the countries and number "
    "of records in each cluster."
)


for cluster in range(number_of_clusters):

    countries = cluster_countries.get(cluster, [])

    count = cluster_record_counts.get(cluster, 0)

    st.sidebar.markdown(
        f"**Cluster {cluster}**"
    )

    st.sidebar.write(
        f"Records: {count}"
    )

    if countries:

        st.sidebar.write(
            "Countries: " + ", ".join(countries)
        )

    else:

        st.sidebar.write(
            "Countries: Not available"
        )

    st.sidebar.divider()


st.sidebar.markdown("**Noise (-1)**")

st.sidebar.write(
    f"Records: {noise_count}"
)

st.sidebar.write(
    "Countries classified by DBSCAN as noise/outliers."
)


# MAIN PAGE

st.subheader("Select a Country")

st.write(
    "Select a country from the dataset. Its original "
    "development indicators will be loaded. You can "
    "change the values and test the model."
)


# COUNTRY SELECTION

country_list = sorted(
    df["Country"]
    .dropna()
    .astype(str)
    .unique()
)

selected_country = st.selectbox(
    "Select Country",
    country_list
)


# GET SELECTED COUNTRY ROW

country_rows = df[
    df["Country"].astype(str) == selected_country
]

if country_rows.empty:

    st.error("Selected country was not found.")
    st.stop()


selected_index = country_rows.index[0]

selected_row = df.loc[selected_index]


# ORIGINAL DBSCAN CLUSTER


original_cluster = int(
    cluster_labels[selected_index]
)


if original_cluster == -1:

    original_cluster_text = "Noise (-1)"

else:

    original_cluster_text = (
        f"Cluster {original_cluster}"
    )


st.info(
    f"**Original DBSCAN Cluster for "
    f"{selected_country}:** {original_cluster_text}"
)


# INPUT SECTION

st.subheader(" Country Development Indicators")

st.write(
    "The values below are loaded from the selected country. "
    "You can change any value before clicking Predict Cluster."
)


input_values = {}


with st.form("country_form"):

    cols = st.columns(3)

    for i, feature in enumerate(feature_names):

        if feature not in df.columns:

            continue

        numeric_column = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

        min_value = float(
            numeric_column.min()
        )

        max_value = float(
            numeric_column.max()
        )

        original_value = pd.to_numeric(
            selected_row[feature],
            errors="coerce"
        )

        if pd.isna(original_value):

            default_value = float(
                numeric_column.median()
            )

        else:

            default_value = float(
                original_value
            )

        # Prevent equal min/max
        if min_value == max_value:

            min_value -= 1
            max_value += 1

        # Keep default inside allowed range
        default_value = max(
            min_value,
            min(max_value, default_value)
        )

        with cols[i % 3]:

            input_values[feature] = st.number_input(
                feature,
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                format="%.6f"
            )

    submitted = st.form_submit_button(
        "🔍 Predict Cluster"
    )


# CHECK WHETHER VALUES WERE CHANGED


def values_are_changed():

    for feature in feature_names:

        if feature not in df.columns:
            continue

        original_value = pd.to_numeric(
            selected_row[feature],
            errors="coerce"
        )

        entered_value = input_values[feature]

        if pd.isna(original_value):

            continue

        if not np.isclose(
            float(original_value),
            float(entered_value),
            rtol=1e-9,
            atol=1e-9
        ):

            return True

    return False


# MODIFIED INPUT DBSCAN ASSIGNMENT
# ============================================================

def assign_modified_input(new_data):

    core_samples = dbscan_model.components_

    core_labels = dbscan_model.labels_[
        dbscan_model.core_sample_indices_
    ]

    if len(core_samples) == 0:

        return -1, None

    distances = np.linalg.norm(
        core_samples - new_data,
        axis=1
    )

    nearest_index = np.argmin(
        distances
    )

    nearest_distance = float(
        distances[nearest_index]
    )

    if nearest_distance <= dbscan_model.eps:

        predicted_cluster = int(
            core_labels[nearest_index]
        )

    else:

        predicted_cluster = -1

    return predicted_cluster, nearest_distance


# ============================================================
# PREDICTION
# ============================================================

if submitted:

    changed = values_are_changed()


    # ========================================================
    # IMPORTANT:
    # IF NOTHING WAS CHANGED
    # USE THE ORIGINAL DBSCAN LABEL
    # ========================================================

    if not changed:

        predicted_cluster = original_cluster

        distance = None

        st.subheader(" Prediction Result")

        st.write(
            f"**Country:** {selected_country}"
        )

        st.info(
            "The original values of the selected country "
            "were used for prediction."
        )


        # ----------------------------------------------------
        # ORIGINAL CLUSTER RESULT
        # ----------------------------------------------------

        if predicted_cluster == -1:

            st.warning(
                "Predicted Cluster: **Noise (-1)**"
            )

            st.write(
                "This country is classified as Noise / "
                "Outlier by DBSCAN."
            )

            st.write(
                f"**Number of noise records:** {noise_count}"
            )

        else:

            countries = cluster_countries.get(
                predicted_cluster,
                []
            )

            record_count = cluster_record_counts.get(
                predicted_cluster,
                0
            )

            st.success(
                f"Predicted Cluster: "
                f"**Cluster {predicted_cluster}**"
            )

            st.write(
                f"**Number of records in Cluster "
                f"{predicted_cluster}:** {record_count}"
            )

            st.write(
                f"**Countries in Cluster "
                f"{predicted_cluster}:**"
            )

            st.write(
                ", ".join(countries)
            )

            st.write(
                f"**Cluster {predicted_cluster} "
                f"represents the group containing:**"
            )

            st.write(
                ", ".join(countries)
            )


        st.write(
            f"**DBSCAN EPS:** {dbscan_model.eps}"
        )


    # ========================================================
    # IF VALUES WERE CHANGED
    # CALCULATE NEW CLUSTER
    # ========================================================

    else:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        try:

            scaled_input = scaler.transform(
                input_df
            )

            predicted_cluster, distance = (
                assign_modified_input(
                    scaled_input[0]
                )
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.error(str(e))
            st.stop()


        st.subheader(" Prediction Result")

        st.write(
            f"**Country:** {selected_country}"
        )

        st.info(
            "The input values were modified, so the "
            "application calculated the cluster using "
            "the modified values."
        )


        # ----------------------------------------------------
        # MODIFIED CLUSTER RESULT
        # ----------------------------------------------------

        if predicted_cluster == -1:

            st.warning(
                "Predicted Cluster: **Noise (-1)**"
            )

            st.write(
                "The modified input is not close enough "
                "to the core points of an existing "
                "DBSCAN cluster."
            )

            st.write(
                f"**Number of noise records:** {noise_count}"
            )

        else:

            countries = cluster_countries.get(
                predicted_cluster,
                []
            )

            record_count = cluster_record_counts.get(
                predicted_cluster,
                0
            )

            st.success(
                f"Predicted Cluster: "
                f"**Cluster {predicted_cluster}**"
            )

            st.write(
                f"**Number of records in Cluster "
                f"{predicted_cluster}:** {record_count}"
            )

            st.write(
                f"**Countries in Cluster "
                f"{predicted_cluster}:**"
            )

            st.write(
                ", ".join(countries)
            )

            st.write(
                f"**Cluster {predicted_cluster} "
                f"represents the group containing:**"
            )

            st.write(
                ", ".join(countries)
            )


        # ----------------------------------------------------
        # DISTANCE
        # ----------------------------------------------------

        if distance is not None:

            st.write(
                f"**Distance from nearest DBSCAN "
                f"core point:** {distance:.4f}"
            )

        st.write(
            f"**DBSCAN EPS:** {dbscan_model.eps}"
        )


# ============================================================
# DATASET INFORMATION
# ============================================================

st.subheader(" Dataset Information")

st.write(
    f"**Dataset:** {EXCEL_FILE}"
)

st.write(
    f"**Number of records:** {len(df)}"
)

st.write(
    f"**Number of columns:** {len(df.columns)}"
)

st.write(
    f"**Number of model features:** {len(feature_names)}"
)