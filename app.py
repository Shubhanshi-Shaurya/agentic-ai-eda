from langchain_ollama import OllamaLLM
import pandas as pd 
import streamlit as st 

@st.cache_resource
def load_model():
    llm=OllamaLLM(model="mistral")

    return llm


@st.cache_data
def load_data(file):
    file_name=file.name
    try:
        if file_name.endswith('.csv'):
            st.success("Detected Format :**CSV**")
            return pd.read_csv(file)
        elif file_name.endswith('.xlsx'):
            st.success("Detected Format :**Excel (XLSX)**")
            return pd.read_excel(file)
    except Exception as e:
        st.error(f"Error loading file: {e}")


llm=load_model()

st.set_page_config("AI EDA Agent")
st.title("Agentic AI Pipeline to Automate EDA")


with st.sidebar:
    st.header("File Uploader")
    uploaded_file=st.file_uploader("Choose a file",type=["csv","xlsx"])

    process_button=st.button("Process file")

if uploaded_file and process_button:
    df=load_data(uploaded_file)

    schema_info={
    "columns":df.columns.to_list(),
    "dtypes":df.dtypes.astype(str).to_dict(),
    "missing_values":df.isnull().sum().to_dict(),
    "shape":df.shape
    }

    print(schema_info)

    prompt=f"""
        You are a data scientist.

        Here is dataset metadata:
        {schema_info}
        Write Python code using pandas, matplotlib and seaborn to:
        1. Generate summary statistics
        2. Plot distributions for numerical columns
        3. Plot correlation heatmap
        4. Identify missing values visually

        Only return executable Python code.
    """

    generated_code=llm.invoke(prompt)

    # print(generated_code)
    st.subheader("Python code for EDA")
    st.write(generated_code)

    analysis_summary=df.describe(include="all").to_string()

    insight_prompt = f"""
        You are a senior data scientist.

        Here are summary statistics:
        {analysis_summary}

        Provide:
        - Key patterns
        - Potential data quality issues
        - Interesting correlations
        - Recommendations for modeling
    """

    insights = llm.invoke(insight_prompt)

    # print(insights)
    st.subheader("Insights : ")
    st.write(insights)






