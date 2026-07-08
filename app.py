import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Event Price Prediction",
    page_icon="🎉",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.main{
    background:linear-gradient(to right,#eef2f3,#dfe9f3);
}

h1{
    text-align:center;
    color:#0E4D92;
}

.stButton>button{
    width:100%;
    height:55px;
    border:none;
    border-radius:10px;
    background:#0E4D92;
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:#1565C0;
}

.prediction{
    background:linear-gradient(90deg,#00C853,#43A047);
    padding:30px;
    border-radius:15px;
    text-align:center;
    color:white;
    font-size:32px;
    font-weight:bold;
}

.small{
    font-size:18px;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------

df = pd.read_csv("event_price_prediction_dataset.csv")

# ---------------- LOAD MODEL ----------------

with open("event_price_model.pkl","rb") as file:
    model = pickle.load(file)

# ---------------- LABEL ENCODERS ----------------

event_encoder = LabelEncoder()
venue_encoder = LabelEncoder()
catering_encoder = LabelEncoder()
decoration_encoder = LabelEncoder()

event_encoder.fit(df["Event_Type"])
venue_encoder.fit(df["Venue"])
catering_encoder.fit(df["Catering"])
decoration_encoder.fit(df["Decoration"])

# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 Dataset Information")

st.sidebar.success(f"Minimum Guests : {df['Guests'].min()}")
st.sidebar.success(f"Maximum Guests : {df['Guests'].max()}")

# ---------------- TITLE ----------------

st.title("🎉 Event Price Prediction System")

st.markdown(
"""
### Predict the estimated total event price based on event details.
"""
)

st.markdown("---")

# ---------------- INPUTS ----------------

min_guest = int(df["Guests"].min())
max_guest = int(df["Guests"].max())

left, right = st.columns(2)

with left:

    event = st.selectbox(
        "🎈 Event Type",
        event_encoder.classes_
    )

    guests = st.slider(
        "👥 Number of Guests",
        min_value=min_guest,
        max_value=max_guest,
        value=100,
        step=10
    )

    venue = st.selectbox(
        "🏨 Venue",
        venue_encoder.classes_
    )

with right:

    catering = st.selectbox(
        "🍽 Catering",
        catering_encoder.classes_
    )

    decoration = st.selectbox(
        "🎀 Decoration",
        decoration_encoder.classes_
    )

    duration = st.slider(
        "⏰ Duration (Hours)",
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )

st.markdown("")

# ---------------- PREDICTION ----------------

if st.button("Predict Event Price"):

    event_encoded = event_encoder.transform([event])[0]
    venue_encoded = venue_encoder.transform([venue])[0]
    catering_encoded = catering_encoder.transform([catering])[0]
    decoration_encoded = decoration_encoder.transform([decoration])[0]

    input_df = pd.DataFrame({
        "Event_Type":[event_encoded],
        "Guests":[guests],
        "Venue":[venue_encoded],
        "Catering":[catering_encoded],
        "Decoration":[decoration_encoded],
        "Duration_Hours":[duration]
    })

    prediction = model.predict(input_df)[0]

    st.balloons()

    st.markdown(
        f"""
        <div class="prediction">
            <div class="small">💰 Estimated Event Price</div>
            ₹ {prediction:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("---")

st.caption("Developed using Random Forest Regression | Streamlit")