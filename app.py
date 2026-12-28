import os
import logging

# ---------- Hide harmless TensorFlow / Windows warnings (must be before importing tensorflow) ----------
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "model.pkl")
LOG_FILE = os.path.join(BASE_DIR, "prediction_log.csv")
LOG_COLUMNS = ["Name", "Age", "Satisfaction"]

# ---------- Page Setup ----------
st.set_page_config(
    page_title="Airline Satisfaction Predictor",
    page_icon="✈️",
    layout="centered",
)

# ---------- Subtle Professional Styling ----------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 820px;
    }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 12px 16px;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
    }
    .app-subtitle {
        color: rgba(250, 250, 250, 0.72);
        font-size: 1rem;
        margin-top: -0.4rem;
        margin-bottom: 1.25rem;
    }
    .section-card {
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 12px;
        padding: 1rem 1.2rem 0.5rem 1.2rem;
        margin-bottom: 1rem;
        background: rgba(128, 128, 128, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Load Single model.pkl Bundle ----------
@st.cache_resource
def load_model_bundle():
    bundle = joblib.load(MODEL_FILE)
    model = tf.keras.models.model_from_json(bundle["model_config"])
    model.set_weights(bundle["model_weights"])
    return (
        model,
        bundle["scaler"],
        bundle["columns"],
        bundle["outlier_bounds"],
        bundle.get("best_params", {}),
        bundle.get("metrics", {}),
    )

model, scaler, columns, bounds, best_params, metrics = load_model_bundle()

# ---------- Sidebar: Model Summary ----------
with st.sidebar:
    st.header("🤖 Model Overview")
    st.caption("Optuna-tuned Artificial Neural Network loaded from `model.pkl`.")
    if "optuna_best" in metrics:
        m = metrics["optuna_best"]
        st.metric("Test Accuracy", f"{m['accuracy']:.2%}")
        st.metric("Test F1 Score", f"{m['f1']:.2%}")
        st.metric("Precision", f"{m['precision']:.2%}")
        st.metric("Recall", f"{m['recall']:.2%}")
    if best_params:
        with st.expander("Optuna Best Hyperparameters", expanded=True):
            n_layers = best_params.get("n_layers", 0)
            units = [best_params.get(f"units_l{i}") for i in range(n_layers)]
            lines = [
                f"- **Hidden Layers:** {n_layers}",
                f"- **Units per Layer:** {', '.join(str(u) for u in units)}" if units else None,
                f"- **Activation:** {best_params.get('activation', 'N/A').upper()}",
                f"- **Dropout Rate:** {best_params.get('dropout_rate', 0)}",
                f"- **Learning Rate:** {best_params.get('learning_rate', 0):.5f}",
                f"- **Batch Size:** {best_params.get('batch_size', 'N/A')}",
            ]
            st.markdown("\n".join(line for line in lines if line))

# ---------- Header ----------
st.title("✈️ Airline Passenger Satisfaction Predictor")
st.markdown(
    '<p class="app-subtitle">Predict passenger satisfaction from trip details and service ratings, and save results to <code>prediction_log.csv</code>.</p>',
    unsafe_allow_html=True,
)

# ---------- Typical Values (Medians from Training Data for Optional Fields) ----------
typical_values = {
    "Departure and Arrival Time Convenience": 3,
    "Ease of Online Booking": 3,
    "Check-in Service": 3,
    "On-board Service": 4,
    "Leg Room Service": 4,
    "Cleanliness": 3,
    "Food and Drink": 3,
    "Gate Location": 3,
    "In-flight Service": 4,
    "Baggage Handling": 4,
}

# ---------- Rating Helper ----------
RATING_LABELS = {
    0: "0 - N/A",
    1: "1 - Poor",
    2: "2 - Fair",
    3: "3 - Average",
    4: "4 - Good",
    5: "5 - Excellent",
}

def rating_slider(label, default=3, key=None):
    return st.select_slider(
        label,
        options=[0, 1, 2, 3, 4, 5],
        value=default,
        format_func=lambda x: RATING_LABELS[x],
        key=key,
    )

# ---------- CSV Log Helpers (Name, Age, Satisfaction) ----------
def ensure_log_file():
    if not os.path.exists(LOG_FILE) or os.path.getsize(LOG_FILE) == 0:
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(LOG_FILE, index=False)

def read_log():
    ensure_log_file()
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    if first_line == ",".join(LOG_COLUMNS):
        return pd.read_csv(LOG_FILE)
    return pd.read_csv(LOG_FILE, names=LOG_COLUMNS, header=None)

def log_prediction(name, age, status):
    log_df = read_log()
    new_entry = pd.DataFrame([{
        "Name": name.strip(),
        "Age": int(age),
        "Satisfaction": status,
    }])
    log_df = pd.concat([log_df, new_entry], ignore_index=True)
    log_df.to_csv(LOG_FILE, index=False)

# ---------- Session State Helpers ----------
if "clear_name" not in st.session_state:
    st.session_state.clear_name = False
if "last_result" not in st.session_state:
    st.session_state.last_result = None

if st.session_state.clear_name:
    st.session_state.passenger_name_input = ""
    st.session_state.clear_name = False

# ---------- 1. Passenger Details ----------
st.subheader("1. Passenger Details")
col1, col2, col3 = st.columns([2.2, 1, 1.3])
with col1:
    name = st.text_input("Passenger Name *", placeholder="e.g. Srinivas", key="passenger_name_input")
with col2:
    age = st.number_input("Age *", min_value=1, max_value=100, value=35)
with col3:
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)

# ---------- 2. Trip & Flight Details ----------
st.subheader("2. Trip & Flight Details")
t1, t2 = st.columns(2)
with t1:
    travel_type = st.radio("Type of Travel *", ["Business", "Personal"], horizontal=True)
with t2:
    customer_type = st.radio("Customer Type *", ["Returning", "First-time"], horizontal=True)

travel_class = st.radio("Cabin Class *", ["Business", "Economy", "Economy Plus"], horizontal=True)

f1, f2 = st.columns(2)
with f1:
    flight_distance = st.number_input("Flight Distance (miles)", min_value=50, max_value=5000, value=844, step=50)
with f2:
    delay_mins = st.number_input("Flight Delay (mins)", min_value=0, max_value=300, value=0, step=5)

# ---------- 3. Key Service Ratings ----------
st.subheader("3. Key Service Ratings")
st.caption("These features have the strongest impact on passenger satisfaction.")

s1, s2 = st.columns(2)
with s1:
    online_boarding = rating_slider("Online Boarding * (Top Driver)", default=3, key="boarding")
    wifi = rating_slider("In-flight Wifi Service *", default=3, key="wifi")
with s2:
    entertainment = rating_slider("In-flight Entertainment *", default=3, key="entertainment")
    seat_comfort = rating_slider("Seat Comfort *", default=3, key="seat")

# ---------- Optional Secondary Ratings ----------
with st.expander("Adjust Secondary Ratings (Optional — defaults to training medians)"):
    opt1, opt2 = st.columns(2)
    with opt1:
        baggage = rating_slider("Baggage Handling", default=typical_values["Baggage Handling"], key="baggage")
        inflight_service = rating_slider("In-flight Service", default=typical_values["In-flight Service"], key="service")
    with opt2:
        cleanliness = rating_slider("Cleanliness", default=typical_values["Cleanliness"], key="clean")
        food_drink = rating_slider("Food and Drink", default=typical_values["Food and Drink"], key="food")

# ---------- Predict & Save to CSV ----------
st.write("")
if st.button("Predict Satisfaction", type="primary", width="stretch"):
    if not name.strip():
        st.warning("Please enter the Passenger Name before predicting.")
    else:
        data = typical_values.copy()
        data.update({
            "Gender": gender,
            "Age": age,
            "Type of Travel": travel_type,
            "Customer Type": customer_type,
            "Class": travel_class,
            "Flight Distance": flight_distance,
            "Departure Delay": delay_mins,
            "Arrival Delay": delay_mins,
            "Online Boarding": online_boarding,
            "In-flight Wifi Service": wifi,
            "In-flight Entertainment": entertainment,
            "Seat Comfort": seat_comfort,
            "Baggage Handling": baggage,
            "In-flight Service": inflight_service,
            "Cleanliness": cleanliness,
            "Food and Drink": food_drink,
        })
        row = pd.DataFrame([data])

        # Apply exact outlier bounds from training
        for col, (low, high) in bounds.items():
            if col in row.columns:
                row[col] = row[col].clip(low, high)

        # One-hot encode and align column order with training
        row = pd.get_dummies(row)
        row = row.reindex(columns=columns, fill_value=0).astype(float)

        # Scale and predict
        row_scaled = scaler.transform(row)
        probability = float(model.predict(row_scaled, verbose=0)[0][0])
        status = "Satisfied" if probability >= 0.5 else "Not Satisfied"

        log_prediction(name, age, status)
        st.session_state.last_result = {
            "name": name.strip(),
            "status": status,
            "probability": probability,
        }
        st.session_state.clear_name = True
        st.rerun()

# Show latest prediction banner
if st.session_state.last_result:
    res = st.session_state.last_result
    if res["status"] == "Satisfied":
        st.success(
            f"**{res['name']}** is predicted to be **SATISFIED** ({res['probability']:.1%} confidence) — saved to `prediction_log.csv`."
        )
    else:
        st.error(
            f"**{res['name']}** is predicted to be **NOT SATISFIED** ({(1 - res['probability']):.1%} confidence of dissatisfaction) — saved to `prediction_log.csv`."
        )

# ---------- Display & Manage Prediction Records CSV ----------
st.divider()
st.subheader("📋 Saved Prediction Records")
st.caption("All predictions are saved automatically to `prediction_log.csv`.")

log_df = read_log()

if len(log_df) > 0:
    # KPI Summary Row
    total = len(log_df)
    satisfied_count = int((log_df["Satisfaction"] == "Satisfied").sum())
    not_satisfied_count = total - satisfied_count
    sat_rate = (satisfied_count / total) * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", total)
    m2.metric("Satisfied", satisfied_count)
    m3.metric("Not Satisfied", not_satisfied_count)
    m4.metric("Satisfaction Rate", f"{sat_rate:.0f}%")

    # Search & Filter Controls
    f_col1, f_col2 = st.columns([1.6, 1.4])
    with f_col1:
        search_query = st.text_input(
            "Search by passenger name",
            placeholder="Type a name to filter...",
            label_visibility="collapsed",
        )
    with f_col2:
        status_filter = st.radio(
            "Filter status",
            ["All", "Satisfied", "Not Satisfied"],
            horizontal=True,
            label_visibility="collapsed",
        )

    filtered_df = log_df.copy()
    if search_query.strip():
        filtered_df = filtered_df[
            filtered_df["Name"].astype(str).str.contains(search_query.strip(), case=False, na=False)
        ]
    if status_filter != "All":
        filtered_df = filtered_df[filtered_df["Satisfaction"] == status_filter]

    display_df = filtered_df.copy()
    display_df.index = range(1, len(display_df) + 1)
    display_df.index.name = "Record #"

    st.dataframe(
        display_df,
        width="stretch",
        column_config={
            "Name": st.column_config.TextColumn("Passenger Name", width="large"),
            "Age": st.column_config.NumberColumn("Age", format="%d", width="small"),
            "Satisfaction": st.column_config.TextColumn("Prediction", width="medium"),
        },
    )

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label="⬇️ Download Records (CSV)",
            data=log_df.to_csv(index=False),
            file_name="prediction_log.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        if st.button("🗑️ Clear All Records", width="stretch"):
            pd.DataFrame(columns=LOG_COLUMNS).to_csv(LOG_FILE, index=False)
            st.session_state.last_result = None
            st.rerun()
else:
    st.info("No predictions saved yet. Enter a passenger above and click **Predict Satisfaction** to add the first record.")
