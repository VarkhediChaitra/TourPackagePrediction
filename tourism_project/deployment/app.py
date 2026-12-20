import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Tourism Package Prediction", page_icon="✈️", layout="centered")

st.title("✈️ Wellness Tourism Package Prediction")
st.write("Enter the customer details below to predict if they will purchase the newly introduced Wellness Tourism Package.")

# Load the trained model pipeline
model_path = os.path.join(os.path.dirname(__file__), 'model.joblib')

@st.cache_resource
def load_model(path):
    if os.path.exists(path):
        return joblib.load(path)
    else:
        st.error(f"Model file not found at: {path}. Please make sure the model is trained and committed.")
        return None

model = load_model(model_path)

# Create input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        type_of_contact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
        city_tier = st.selectbox("City Tier", [1, 2, 3], index=0)
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        number_of_person_visiting = st.slider("Number of Persons Visiting", min_value=1, max_value=10, value=3)
        preferred_property_star = st.selectbox("Preferred Property Star Rating", [3.0, 4.0, 5.0], index=0)
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
        number_of_trips = st.number_input("Number of Trips Annually", min_value=1, max_value=20, value=3, step=1)
        
    with col2:
        passport = st.selectbox("Holds Passport?", ["Yes", "No"])
        own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
        number_of_children_visiting = st.slider("Number of Children Visiting (< 5 yrs)", min_value=0, max_value=5, value=1)
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=200000, value=25000, step=500)
        pitch_satisfaction_score = st.slider("Pitch Satisfaction Score (1-5)", min_value=1, max_value=5, value=3)
        product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
        number_of_followups = st.slider("Number of Follow-ups", min_value=1, max_value=10, value=3)
        duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1.0, max_value=120.0, value=15.0, step=1.0)

    submit_btn = st.form_submit_button("Predict Purchase Likelihood")

if submit_btn and model is not None:
    # Map helper outputs
    passport_encoded = 1 if passport == "Yes" else 0
    own_car_encoded = 1 if own_car == "Yes" else 0
    
    # Assemble inputs into matching dict representation
    input_data = {
        'Age': [float(age)],
        'TypeofContact': [type_of_contact],
        'CityTier': [int(city_tier)],
        'DurationOfPitch': [float(duration_of_pitch)],
        'Occupation': [occupation],
        'Gender': [gender],
        'NumberOfPersonVisiting': [int(number_of_person_visiting)],
        'NumberOfFollowups': [float(number_of_followups)],
        'ProductPitched': [product_pitched],
        'PreferredPropertyStar': [float(preferred_property_star)],
        'MaritalStatus': [marital_status],
        'NumberOfTrips': [float(number_of_trips)],
        'Passport': [passport_encoded],
        'PitchSatisfactionScore': [int(pitch_satisfaction_score)],
        'OwnCar': [own_car_encoded],
        'NumberOfChildrenVisiting': [float(number_of_children_visiting)],
        'Designation': [designation],
        'MonthlyIncome': [float(monthly_income)]
    }
    
    input_df = pd.DataFrame(input_data)
    
    try:
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0][1]
        
        st.subheader("Prediction Result:")
        if prediction == 1:
            st.success(f"🎉 Yes! The customer is likely to purchase the package. (Probability: {proba:.2%})")
        else:
            st.warning(f"❌ No, the customer is unlikely to purchase the package. (Probability: {proba:.2%})")
    except Exception as e:
        st.error(f"An error occurred during inference: {e}")
