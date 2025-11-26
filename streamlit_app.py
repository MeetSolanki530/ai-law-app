import streamlit as st
import requests


st.title("AI Powered Law RAG App For Study Purpose")
query = st.text_area("Enter Situation : ")

if st.button("Response Generation"):

    response = requests.post(url="http://localhost:8000/api/law/query",json={"problem" : query})
    

    st.markdown(response.json().get("response"))


st.markdown("**Note:- In this Application I Have Used Only One Document for RAG Context and this is For Educational Purpose only.**")