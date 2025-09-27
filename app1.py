import streamlit as st
import pickle
import numpy as np
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Load Pickle Files

with open("linear_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("categorical_encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="💯",  # Unicode emoji or path to a custom icon
)

import base64


def get_base64_of_image(img_path):
    with open(img_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()


img_path = "Student Performance Predictor.png"
img_base64 = get_base64_of_image(img_path)


st.markdown("""
    <style>
            
    #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > label > div > p{
            font-size : 25px;
            }

   #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > div > label:nth-child(1) > div.st-bc.st-br.st-bs.st-bt.st-bu.st-bv.st-bw.st-bx.st-by.st-bz.st-c0 > div > p{ 
        font-size : 23px;
        font-weight: bold;
    }
            

    #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > div > label:nth-child(2) > div.st-bc.st-br.st-bs.st-bt.st-bu.st-bv.st-bw.st-bx.st-by.st-bz.st-c0 > div > p{
            font-size : 23px;
            font-weight: bold;}
            
    #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > div > label:nth-child(3) > div.st-bc.st-br.st-bs.st-bt.st-bu.st-bv.st-bw.st-bx.st-by.st-bz.st-c0 > div > p{
            font-size : 23px;
            font-weight: bold;}

    #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > div > label:nth-child(4) > div.st-bc.st-br.st-bs.st-bt.st-bu.st-bv.st-bw.st-bx.st-by.st-bz.st-c0 > div > p
            {
            font-size : 23px;
            font-weight: bold;}


    #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > div > label:nth-child(5) > div.st-bc.st-br.st-bs.st-bt.st-bu.st-bv.st-bw.st-bx.st-by.st-bz.st-c0 > div > p{
            font-size : 23px;
            font-weight: bold;}

    #root > div:nth-child(1) > div.withScreencast > div > div > div > section.st-emotion-cache-1itdyc2.eczjsme18 > div.st-emotion-cache-6qob1r.eczjsme11 > div.st-emotion-cache-1gwvy71.eczjsme12 > div > div > div > div > div:nth-child(2) > div > div > label:nth-child(6) > div.st-bc.st-br.st-bs.st-bt.st-bu.st-bv.st-bw.st-bx.st-by.st-bz.st-c0 > div > p{
            font-size : 23px;
            font-weight: bold;}
    </style>""",
    unsafe_allow_html=True)


# Sidebar Navigation

st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("Go to ⬇️", ["🏠 Home", "📊 Data Visualization","🗄️ Prediction App", "📓 EDA Notebook","📈 Future Enhancements", "ℹ️ About"])


# HOME PAGE

if page == "🏠 Home":
    st.markdown(
    """
    <style>
    .custom-img {
        display: block;
        margin-left: auto;
        margin-right: auto;
        width: 300px;        /* change width */
        height: auto;        /* auto adjust height */
        border-radius: 15px; /* rounded corners */
        box-shadow: 0px 4px 12px rgba(0,0,0,0.4); /* shadow */
    }
    </style>
    """,
    unsafe_allow_html=True
    )

    st.markdown(
    f'<img src="data:image/png;base64,{img_base64}" class="custom-img">',
    unsafe_allow_html=True
    )


    st.markdown(
        """
        <h1 style="text-align: center; color: #2E86C1;">🎓 Student Performance Prediction</h1>
        <p style="text-align: center; font-size:18px;">
        Welcome to the <b>Student Performance Prediction App</b>.<br>
        This app uses <b>Machine Learning</b> to predict students' 
        <b>Average Score</b> and based on average score predict whether they <b>Pass</b> or <b>Fail</b>.
        </p>
        <hr>
        """,
        unsafe_allow_html=True
    )

# 📊 Data Visualization

elif page ==   "📊 Data Visualization":
    df = pd.read_csv("StudentsPerformance.csv")

    st.header("📊 Data Visualization")


# --- Correlation Heatmap ---
    st.subheader("Correlation Heatmap")

    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include=['object']).columns:
        df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col].astype(str))

    numeric_df = df_encoded.select_dtypes(include=['int64','float64'])

    if not numeric_df.empty:
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)
    else:
        st.warning("No numeric columns available for correlation heatmap.")

    # --- Distribution of Math Scores ---
    if "math score" in df.columns:
        st.subheader("Distribution of Math Scores")
        fig, ax = plt.subplots()
        sns.histplot(df["math score"], bins=20, kde=True, ax=ax)
        st.pyplot(fig)  

    # --- Average Math Score by Gender ---
    if "gender" in df.columns and "math_score" in df.columns:
        st.subheader("Average Math Score by Gender")
        fig, ax = plt.subplots()
        sns.barplot(x="gender", y="math score", data=df, ax=ax, ci=None)
        st.pyplot(fig)

    # --- Reading vs Writing Score Scatterplot ---
    if "reading score" in df.columns and "writing score" in df.columns:
        st.subheader("Reading vs Writing Scores")
        fig, ax = plt.subplots()
        sns.scatterplot(x="reading score", y="writing score", data=df, hue=df["gender"] if "gender" in df.columns else None, ax=ax)
        st.pyplot(fig)

    # --- Boxplot: Scores by Parental Education ---
    if "parental level of education" in df.columns and "math score" in df.columns:
        st.subheader("Math Score by Parental Education")
        fig, ax = plt.subplots(figsize=(10,6))
        sns.boxplot(x="parental level of education", y="math score", data=df, ax=ax)
        plt.xticks(rotation=30)
        st.pyplot(fig)

# PREDICTION PAGE

elif page == "🗄️ Prediction App":
    st.header("🗄️ Student Performance Prediction")

    st.write("### 🔽 Enter Student Details:")

    # Input features
    gender = st.selectbox("Gender", encoders["gender"].classes_)
    race = st.selectbox("Race/Ethnicity", encoders["race/ethnicity"].classes_)
    parent_edu = st.selectbox("Parental Level of Education", encoders["parental level of education"].classes_)
    lunch = st.selectbox("Lunch Type", encoders["lunch"].classes_)
    prep = st.selectbox("Test Preparation Course", encoders["test preparation course"].classes_)

    math_score = st.number_input("Math Score", min_value=0, max_value=100, step=1)
    reading_score = st.number_input("Reading Score", min_value=0, max_value=100, step=1)
    writing_score = st.number_input("Writing Score", min_value=0, max_value=100, step=1)

    # Encoding categorical inputs
    def encode_input(col, value):
        return encoders[col].transform([value])[0]

    gender_encoded = encode_input("gender", gender)
    race_encoded = encode_input("race/ethnicity", race)
    parent_edu_encoded = encode_input("parental level of education", parent_edu)
    lunch_encoded = encode_input("lunch", lunch)
    prep_encoded = encode_input("test preparation course", prep)

    # Prepare input for model
    input_data = np.array([[gender_encoded, race_encoded, parent_edu_encoded,lunch_encoded, prep_encoded, math_score, 
    reading_score, writing_score]])

    # Prediction
    if st.button("🔮 Predict Performance"):
        avg_score = model.predict(input_data)[0]
        result = "✅ Pass" if avg_score >= 40 else "❌ Fail"

        # st.success(f"📊 Predicted Average Score: {avg_score:.2f}")
        # st.info(f"🎯 Result: {result}")
        st.subheader(f"📊 Predicted Average Score: {avg_score:.2f}")
        st.subheader(f"🎯 Result: {result}")

        

elif page == "📓 EDA Notebook":
    st.header("📓 Student Performance EDA Notebook")
    with open("eda.html", "r", encoding="utf-8") as f:
        notebook_html = f.read()
    st.components.v1.html(notebook_html, height=800, scrolling=True)

elif page == "📈 Future Enhancements":
     st.header("📈 Future improvements and intgrations")
     st.markdown("""In the future, this project can be extended with several advanced features to make it more robust, intelligent, and user-friendly:

### 1. AI-Generated Personalized Advice

##### Integrating large language models (such as Google Gemini or OpenAI GPT) to provide students with tailored study recommendations based on their predicted performance, learning patterns, and weaknesses.

##### For example, if a student is predicted to score lower in mathematics, the system could generate specific advice such as focusing on algebra practice, attempting more problem-solving exercises, or adopting spaced repetition techniques.

### 2. Dynamic Dashboard for Students and Admins

##### A role-based dashboard where students can track their progress over time, and administrators/teachers can monitor class performance, identify at-risk students, and provide targeted interventions.

### 3. Automated Report Generation

##### The system could generate downloadable performance reports in PDF/Excel format, including predictions, visualizations, and AI-generated advice for students and parents.

### 4. Continuous Model Improvement

##### Implementing a feedback loop where new student performance data can be fed back into the model, allowing it to improve accuracy over time.""")

# ABOUT PAGE

elif page == "ℹ️ About":
    st.header("ℹ️ About This Project")
    st.markdown(
    """
        **Dataset:** [StudentsPerformance - Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)  
        **Features Used:** Gender, Race/Ethnicity, Parental Education, Lunch, Test Preparation, Subject Scores  
        **Model:** Linear Regression (Pickle Saved)  
        **Prediction:** Average Score + Pass/Fail Status  

        🛠 Built with **Streamlit, Scikit-learn, and Python**
    The Student Performance Prediction System is a machine learning–based web application designed to analyze student-related data and predict their academic performance. The primary objective of this project is to assist students, teachers, and educational institutions in identifying factors that influence performance and to provide insights that can help improve learning outcomes.

    The system allows users to:

    Input student details such as gender, parental education level, lunch type, test preparation course, and scores in subjects like math, reading, and writing.

    Predict academic performance using trained machine learning models.

    Visualize data through interactive graphs, charts, and heatmaps to understand trends and correlations.
    

    This project is built using Python, Streamlit, Pandas, Scikit-learn, and Seaborn, making it lightweight, interactive, and easily deployable. It not only demonstrates the application of machine learning in education but also showcases how AI can be integrated into real-world systems to provide meaningful guidance and decision support.
            """
    )
