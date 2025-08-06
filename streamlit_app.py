import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# ---- Load dataset ----
df = pd.read_csv("extended_stress_detection_data.csv")
df.fillna(df.mode().iloc[0], inplace=True)

# ---- Selected features ----
selected_features = [
    'Age',
    'Gender',
    'Occupation',
    'Marital_Status',
    'Sleep_Duration',
    'Wake_Up_Time',
    'Bed_Time',
    'Physical_Activity',
    'Screen_Time',
    'Caffeine_Intake',
    'Alcohol_Intake',
    'Smoking_Habit'
]

# Keep only selected features + target
df = df[selected_features + ['Stress_Detection']]

# ---- Map Stress_Detection to binary target ----
mapping = {'Low': 'Stable', 'Medium': 'Stable', 'High': 'Unstable'}
df['Mood Stability'] = df['Stress_Detection'].map(mapping)

# ---- Encode categorical variables ----
df_encoded = pd.get_dummies(df[selected_features])
X = df_encoded
y = df['Mood Stability'].map({'Stable': 1, 'Unstable': 0})

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- Train model ----
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ---- Streamlit App ----
st.title("🧠 Mood Stability Prediction App")

st.markdown("Enter your daily activity details to predict your **Mood Stability**.")

with st.form("prediction_form"):
    # Collect inputs for all selected features
    user_input = {}
    for col in selected_features:
        example_value = df[col].iloc[0]
        
        if df[col].dtype == 'object':
            options = list(df[col].unique())
            user_input[col] = st.selectbox(f"{col}", options, index=options.index(example_value))
        else:
            user_input[col] = st.number_input(f"{col}", value=float(example_value))
    
    submitted = st.form_submit_button("Predict")

if submitted:
    # Prepare input for prediction
    input_df = pd.DataFrame([user_input])
    encoded_input = pd.get_dummies(input_df)
    encoded_input = encoded_input.reindex(columns=X.columns, fill_value=0)

    # Make prediction
    prediction = model.predict(encoded_input)[0]
    result = "Stable" if prediction == 1 else "Unstable"

    st.subheader("🧠 Prediction Result")
    st.success(f"Your Mood Stability is predicted to be **{result}**.")

    # Model evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.write(f"📊 **Model Accuracy on Test Data:** {acc*100:.2f}%")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred, target_names=["Unstable", "Stable"]))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Unstable', 'Stable'],
                yticklabels=['Unstable', 'Stable'], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
