import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px

from db import init_db, seed_from_csv, get_conn

DATA_PATH = Path("data/mobile-data-usage-pattern-dataset_sri-lanka.csv")
MODEL_PATH = Path("models/model.pkl")

st.set_page_config(page_title="Mobile Data Usage Prediction", page_icon="📶", layout="wide")

# ---- Simple CSS for nicer UI ----
st.markdown("""
<style>
.block-container {padding-top: 1.2rem;}
[data-testid="stMetricValue"] {font-size: 2rem;}
div.stButton > button {border-radius: 10px; padding: 0.6rem 1rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def fetch_all():
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM usage_records", conn)
    conn.close()
    return df

def insert_row(row: dict):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO usage_records
        (usage_id,user_id,plan_id,usage_date,time_block,call_minutes,sms_count,network_type,device_type,
         location_city,location_state,location_country,is_roaming,data_used_mb)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        row["usage_id"], row["user_id"], row["plan_id"], row["usage_date"], row["time_block"],
        row["call_minutes"], row["sms_count"], row["network_type"], row["device_type"],
        row["location_city"], row["location_state"], row["location_country"],
        1 if row["is_roaming"] else 0,
        row["data_used_mb"]
    ))
    conn.commit()
    conn.close()

def update_row(usage_id: str, row: dict):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        UPDATE usage_records SET
        user_id=?, plan_id=?, usage_date=?, time_block=?, call_minutes=?, sms_count=?, network_type=?, device_type=?,
        location_city=?, location_state=?, location_country=?, is_roaming=?, data_used_mb=?
        WHERE usage_id=?
    """, (
        row["user_id"], row["plan_id"], row["usage_date"], row["time_block"],
        row["call_minutes"], row["sms_count"], row["network_type"], row["device_type"],
        row["location_city"], row["location_state"], row["location_country"],
        1 if row["is_roaming"] else 0,
        row["data_used_mb"],
        usage_id
    ))
    conn.commit()
    conn.close()

def delete_row(usage_id: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM usage_records WHERE usage_id=?", (usage_id,))
    conn.commit()
    conn.close()

# ---- init ----
init_db()
csv_df = pd.read_csv(DATA_PATH)
seed_from_csv(csv_df)

model = load_model()

st.title("📶 Mobile Data Usage Prediction Dashboard")
st.caption("Sri Lanka mobile usage pattern dataset | CRUD + ML Prediction")

tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🗂️ CRUD Records", "🔮 Predict"])

# ========== TAB 1: Dashboard ==========
with tab1:
    df = fetch_all()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", int(df.shape[0]))
    c2.metric("Avg Data (MB)", float(df["data_used_mb"].mean()))
    c3.metric("Max Data (MB)", float(df["data_used_mb"].max()))
    c4.metric("Roaming %", float((df["is_roaming"].mean() * 100)) if len(df) else 0.0)

    left, right = st.columns([1, 1])

    with left:
        fig1 = px.histogram(df, x="data_used_mb", nbins=20, title="Data Usage Distribution (MB)")
        st.plotly_chart(fig1, use_container_width=True)

    with right:
        # ✅ FIXED: network_type count chart (works with all pandas versions)
        net_counts = (
            df["network_type"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("network_type")
            .reset_index(name="n")
        )

        fig2 = px.bar(
            net_counts,
            x="network_type",
            y="n",
            title="Network Type Count",
            labels={"network_type": "Network Type", "n": "Count"}
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Latest Records")
    st.dataframe(df.sort_values("usage_date", ascending=False).head(15), use_container_width=True)

# ========== TAB 2: CRUD ==========
with tab2:
    df = fetch_all()

    st.subheader("Create / Update / Delete Records")

    colA, colB = st.columns([1, 1])

    with colA:
        st.markdown("### ➕ Create New")
        with st.form("create_form", clear_on_submit=True):
            usage_id = st.text_input("usage_id (unique)", placeholder="USG9999")
            user_id = st.text_input("user_id", placeholder="SLU123")
            plan_id = st.text_input("plan_id", placeholder="MOBITEL_PREPAID")
            usage_date = st.text_input("usage_date", placeholder="2024-06-01")
            time_block = st.text_input("time_block", placeholder="08:00-11:59")
            call_minutes = st.number_input("call_minutes", min_value=0.0, value=0.0)
            sms_count = st.number_input("sms_count", min_value=0, value=0, step=1)
            network_type = st.selectbox("network_type", sorted(df["network_type"].unique().tolist()))
            device_type = st.selectbox("device_type", sorted(df["device_type"].unique().tolist()))
            location_city = st.selectbox("location_city", sorted(df["location_city"].unique().tolist()))
            location_state = st.selectbox("location_state", sorted(df["location_state"].unique().tolist()))
            location_country = st.selectbox("location_country", sorted(df["location_country"].unique().tolist()))
            is_roaming = st.checkbox("is_roaming", value=False)
            data_used_mb = st.number_input("data_used_mb (actual)", min_value=0.0, value=0.0)

            submitted = st.form_submit_button("Create Record")
            if submitted:
                try:
                    insert_row({
                        "usage_id": usage_id, "user_id": user_id, "plan_id": plan_id,
                        "usage_date": usage_date, "time_block": time_block,
                        "call_minutes": float(call_minutes), "sms_count": int(sms_count),
                        "network_type": network_type, "device_type": device_type,
                        "location_city": location_city, "location_state": location_state,
                        "location_country": location_country, "is_roaming": bool(is_roaming),
                        "data_used_mb": float(data_used_mb)
                    })
                    st.success("✅ Record created!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Create failed: {e}")

    with colB:
        st.markdown("### ✏️ Update / 🗑️ Delete")
        selected = st.selectbox("Select usage_id", sorted(df["usage_id"].unique().tolist()))
        row = df[df["usage_id"] == selected].iloc[0].to_dict()

        with st.form("update_form"):
            user_id_u = st.text_input("user_id", value=row["user_id"])
            plan_id_u = st.text_input("plan_id", value=row["plan_id"])
            usage_date_u = st.text_input("usage_date", value=row["usage_date"])
            time_block_u = st.text_input("time_block", value=row["time_block"])
            call_minutes_u = st.number_input("call_minutes", min_value=0.0, value=float(row["call_minutes"]))
            sms_count_u = st.number_input("sms_count", min_value=0, value=int(row["sms_count"]), step=1)
            network_type_u = st.selectbox("network_type", sorted(df["network_type"].unique().tolist()),
                                          index=sorted(df["network_type"].unique().tolist()).index(row["network_type"]))
            device_type_u = st.selectbox("device_type", sorted(df["device_type"].unique().tolist()),
                                         index=sorted(df["device_type"].unique().tolist()).index(row["device_type"]))
            location_city_u = st.selectbox("location_city", sorted(df["location_city"].unique().tolist()),
                                           index=sorted(df["location_city"].unique().tolist()).index(row["location_city"]))
            location_state_u = st.selectbox("location_state", sorted(df["location_state"].unique().tolist()),
                                            index=sorted(df["location_state"].unique().tolist()).index(row["location_state"]))
            location_country_u = st.selectbox("location_country", sorted(df["location_country"].unique().tolist()),
                                              index=sorted(df["location_country"].unique().tolist()).index(row["location_country"]))
            is_roaming_u = st.checkbox("is_roaming", value=bool(row["is_roaming"]))
            data_used_mb_u = st.number_input("data_used_mb", min_value=0.0, value=float(row["data_used_mb"]))

            up_col1, up_col2 = st.columns(2)
            update_btn = up_col1.form_submit_button("Update")
            delete_btn = up_col2.form_submit_button("Delete")

            if update_btn:
                try:
                    update_row(selected, {
                        "user_id": user_id_u, "plan_id": plan_id_u,
                        "usage_date": usage_date_u, "time_block": time_block_u,
                        "call_minutes": float(call_minutes_u), "sms_count": int(sms_count_u),
                        "network_type": network_type_u, "device_type": device_type_u,
                        "location_city": location_city_u, "location_state": location_state_u,
                        "location_country": location_country_u, "is_roaming": bool(is_roaming_u),
                        "data_used_mb": float(data_used_mb_u)
                    })
                    st.success("✅ Updated!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Update failed: {e}")

            if delete_btn:
                try:
                    delete_row(selected)
                    st.warning("🗑️ Deleted!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Delete failed: {e}")

    st.markdown("### 📄 All Records")
    st.dataframe(fetch_all(), use_container_width=True)

# ========== TAB 3: Predict ==========
with tab3:
    st.subheader("🔮 Predict data_used_mb")

    base_df = fetch_all()
    col1, col2, col3 = st.columns(3)

    with col1:
        user_id = st.text_input("user_id", value="SLU000")
        plan_id = st.selectbox("plan_id", sorted(base_df["plan_id"].unique().tolist()))
        usage_date = st.text_input("usage_date", value="2024-06-01")

    with col2:
        time_block = st.selectbox("time_block", sorted(base_df["time_block"].unique().tolist()))
        network_type = st.selectbox("network_type", sorted(base_df["network_type"].unique().tolist()))
        device_type = st.selectbox("device_type", sorted(base_df["device_type"].unique().tolist()))

    with col3:
        call_minutes = st.number_input("call_minutes", min_value=0.0, value=5.0)
        sms_count = st.number_input("sms_count", min_value=0, value=1, step=1)
        is_roaming = st.checkbox("is_roaming", value=False)

    c4, c5 = st.columns(2)
    with c4:
        location_city = st.selectbox("location_city", sorted(base_df["location_city"].unique().tolist()))
    with c5:
        location_state = st.selectbox("location_state", sorted(base_df["location_state"].unique().tolist()))
    location_country = st.selectbox("location_country", sorted(base_df["location_country"].unique().tolist()))

    if st.button("Predict 📈"):
        X_new = pd.DataFrame([{
            "usage_id": "TEMP",
            "user_id": user_id,
            "plan_id": plan_id,
            "usage_date": usage_date,
            "time_block": time_block,
            "call_minutes": float(call_minutes),
            "sms_count": int(sms_count),
            "network_type": network_type,
            "device_type": device_type,
            "location_city": location_city,
            "location_state": location_state,
            "location_country": location_country,
            "is_roaming": bool(is_roaming),
        }])

        pred = float(model.predict(X_new)[0])
        st.success(f"✅ Predicted data_used_mb: **{pred:.2f} MB**")
        st.info("If you want, you can save this prediction as a new record from CRUD tab (enter data_used_mb as predicted).")
