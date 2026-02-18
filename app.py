import streamlit as st
import pandas as pd
from gpt4all import GPT4All
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_community.llms import GPT4All as LangchainGPT4All

st.set_page_config(page_title="CSV Agent", layout="wide")
st.title("CSV Agent with Auto Downloader")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Data Preview")
    st.dataframe(df.head())


    model_name = "Meta-Llama-3-8B-Instruct.Q4_0.gguf"


    gpt_model = GPT4All(model_name)


    llm = LangchainGPT4All(model=model_name)

    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True
    )

    question = st.text_input("Ask a question about your CSV")

    if question:
        with st.spinner("Thinking..."):
            response = agent.invoke(question)
            st.subheader("Answer")
            st.write(response["output"])
