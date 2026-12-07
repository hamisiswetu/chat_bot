
import streamlit as st
import pandas as pd
import joblib


# =================================
# 1. PAGE CONFIGURATION
# =================================

st.set_page_config(
    page_title="Car AI Dashboard",
    page_icon="🚗",
    layout="wide"
)


# =================================
# 2. LOAD DATASET AND MODEL
# =================================

df = pd.read_csv("Car_chatbot_4000.csv")

model = joblib.load("CAR_CHATBOT_MODEL.joblib")


# =================================
# 3. SIDEBAR FILTERS
# =================================

st.sidebar.title("Car Filters")

brand = st.sidebar.multiselect(
    "Select Brand",
    df["brand"].unique(),
    default=df["brand"].unique()
)

color = st.sidebar.multiselect(
    "Select Color",
    df["color"].unique(),
    default=df["color"].unique()
)

status = st.sidebar.multiselect(
    "Select Status",
    df["status"].unique(),
    default=df["status"].unique()
)


# =================================
# 4. FILTER DATA
# =================================

filtered_df = df[
    (df["brand"].isin(brand)) &
    (df["color"].isin(color)) &
    (df["status"].isin(status))
]


# =================================
# 5. DASHBOARD TITLE
# =================================

st.title("🚗 CAR AI CHATBOT DASHBOARD")

st.write("Car Sales and Availability Analysis")


# =================================
# 6. KPI CARDS
# =================================

col1, col2, col3, col4 = st.columns(4)

total = len(filtered_df)

available = len(
    filtered_df[filtered_df["status"] == "Available"]
)

not_available = len(
    filtered_df[filtered_df["status"] == "Not Available"]
)

average_price = filtered_df["price"].mean()


col1.metric("Total Cars", total)

col2.metric("Available Cars", available)

col3.metric("Not Available", not_available)

col4.metric(
    "Average Price",
    f"TZS {average_price:,.0f}" if total else "-"
)


# =================================
# 7. CHARTS
# =================================

st.subheader("Car Analysis")

col1, col2 = st.columns(2)

with col1:

    st.write("Cars by Brand")

    st.bar_chart(
        filtered_df["brand"].value_counts()
    )


with col2:

    st.write("Cars by Color")

    st.bar_chart(
        filtered_df["color"].value_counts()
    )


col1, col2 = st.columns(2)

with col1:

    st.write("Cars by Status")

    st.bar_chart(
        filtered_df["status"].value_counts()
    )


with col2:

    st.write("Average Price by Brand")

    st.bar_chart(
        filtered_df.groupby("brand")["price"].mean()
    )


# =================================
# 8. CHATBOT
# =================================

st.divider()

st.subheader("💬 Car AI Chatbot")

question = st.text_input(
    "Ask about cars",
    placeholder="Example: Toyota Corolla"
)


if st.button("Search Cars"):

    result = filtered_df.copy()

    if question:

        q = question.lower()

        # Search brand
        result = result[
            result["brand"].str.lower().str.contains(
                q, regex=False
            ) |
            result["model"].str.lower().str.contains(
                q, regex=False
            )
        ]

    if len(result) > 0:

        st.success(f"Found {len(result)} cars")

        st.dataframe(
            result.head(10),
            hide_index=True,
            width="stretch"
        )

    else:

        st.warning("No matching cars found.")


# =================================
# 9. MACHINE LEARNING PREDICTION
# =================================

st.divider()

st.subheader("🔮 Predict Car Status")

col1, col2, col3 = st.columns(3)

with col1:
    car_brand = st.selectbox(
        "Brand",
        sorted(df["brand"].unique())
    )

with col2:
    car_model = st.selectbox(
        "Model",
        sorted(df["model"].unique())
    )

with col3:
    car_color = st.selectbox(
        "Color",
        sorted(df["color"].unique())
    )


year = st.number_input(
    "Year",
    min_value=2000,
    max_value=2030,
    value=2022
)

price = st.number_input(
    "Price (TZS)",
    min_value=1000000,
    value=20000000
)


if st.button("Predict Status"):

    car_text = (
        f"{car_brand} {car_model} "
        f"{year} {car_color} {price}"
    )

    prediction = model.predict([car_text])

    st.success(
        f"Predicted Status: {prediction[0]}"
    )


# =================================
# 10. DATA TABLE
# =================================

st.divider()

st.subheader("📋 Car Dataset")

st.dataframe(
    filtered_df,
    hide_index=True,
    width="stretch"
)


# =================================
# 11. DOWNLOAD DATA
# =================================

csv = filtered_df.to_csv(index=False)

st.download_button(
    "Download Car Data",
    csv,
    "cars.csv",
    "text/csv"
)
