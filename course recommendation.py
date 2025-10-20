import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("course.csv")  # replace with your dataset path

data = load_data()

# Load embedding model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

st.title("🎓 Personalized Course Recommendation System")

# User input
user_input = st.text_area("Enter your interests, skills, or past courses:")

if st.button("Recommend Courses") and user_input:
    # Encode user input
    user_emb = model.encode(user_input, convert_to_tensor=True)
    
    # Encode course descriptions
    course_embs = model.encode(data['description'].tolist(), convert_to_tensor=True)
    
    # Calculate similarity
    sims = util.cos_sim(user_emb, course_embs)[0]
    
    # Get top 5 recommendations
    top_idx = sims.topk(5).indices.tolist()
    st.subheader("Top Recommended Courses:")
    for idx in top_idx:
        st.markdown(f"**{data['title'][idx]}** — {data['category'][idx]} (Rating: {data['rating'][idx]})")
