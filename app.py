import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


st.set_page_config(page_title="House Price Prediction")

df = pd.read_csv("Housing.csv")

print(df.info())
print(df.describe())
print(df.isnull().sum())
df = df.dropna()

columns = ["mainroad","guestroom","basement","hotwaterheating","airconditioning","prefarea"]

for column in columns:
    df[column] = df[column].replace({"yes": 1, "no": 0})

df["furnishingstatus"] = df["furnishingstatus"].replace({"unfurnished": 0, "semi-furnished": 1, "furnished": 2})

X = df[["area","bedrooms","bathrooms","stories","mainroad","guestroom","basement","hotwaterheating","airconditioning","parking","prefarea","furnishingstatus"]]
y = df["price"]

print(X.head())
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=40,)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)
print (score)
st.title("House Price ")
st.subheader("Multiple Regression")
# st.info(f"Model score: {round(score, 2)}")

st.markdown("fill which type of features you want in your house..... ")

with st.form("house_form"):
    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area", value=None, placeholder="Enter area")
        bedrooms = st.number_input("Bedrooms", value=None, placeholder="Enter bedrooms")
        bathrooms = st.number_input("Bathrooms", value=None, placeholder="Enter bathrooms")
        stories = st.number_input("Stories", value=None, placeholder="Enter stories")
        parking = st.number_input("Parking", value=None, placeholder="Enter parking")

    with col2:
        mainroad = st.selectbox("Main Road", ["yes", "no"])
        guestroom = st.selectbox("Guest Room", ["yes", "no"])
        basement = st.selectbox("Basement", ["yes", "no"])
        hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
        airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
        prefarea = st.selectbox("Preferred Area", ["yes", "no"])
        furnishingstatus = st.selectbox("Furnishing Status", ["unfurnished", "semi-furnished", "furnished"])
    
    button = st.form_submit_button("Predict Price")

new_house = pd.DataFrame([{
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "mainroad": 1 if mainroad == "yes" else 0,
    "guestroom": 1 if guestroom == "yes" else 0,
    "basement": 1 if basement == "yes" else 0,
    "hotwaterheating": 1 if hotwaterheating == "yes" else 0,
    "airconditioning": 1 if airconditioning == "yes" else 0,
    "parking": parking,
    "prefarea": 1 if prefarea == "yes" else 0,
    "furnishingstatus": {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}[furnishingstatus],
}])

if button and None in [area, bedrooms, bathrooms, stories, parking]:
    st.warning("Please fill all number boxes.")

if button and None not in [area, bedrooms, bathrooms, stories, parking]:
    price = model.predict(new_house)[0]
    st.success(f"Predicted House Price: INR {price:,.0f}")
