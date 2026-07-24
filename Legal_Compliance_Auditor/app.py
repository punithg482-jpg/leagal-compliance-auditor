import os
import streamlit as st

from agents.workflow import run_compliance_workflow
from agents.qa import answer_question

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Legal Compliance Auditor",
    page_icon="⚖️",
    layout="wide"
)

# ---------------------------------
# Title
# ---------------------------------
st.title("⚖️ Legal Compliance Auditor")

st.write("Upload a legal PDF document to generate a compliance report.")

# ---------------------------------
# PDF Upload
# ---------------------------------
uploaded_file = st.file_uploader(
    "Upload a PDF Document",
    type=["pdf"]
)

# ---------------------------------
# Process PDF
# ---------------------------------
if uploaded_file:

    # Create uploads folder
    os.makedirs("uploads", exist_ok=True)

    # Save uploaded file
    file_path = os.path.join("uploads", uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("✅ PDF uploaded successfully!")

    # Run complete workflow
    with st.spinner("Analyzing Legal Document..."):

        report = run_compliance_workflow(file_path)

    st.success("✅ Compliance Analysis Completed!")

    # ---------------------------------
    # Display Compliance Report
    # ---------------------------------
    st.subheader("📋 Compliance Report")
    st.markdown(report)

    # ---------------------------------
    # Ask Questions About the PDF
    # ---------------------------------
    st.divider()

    st.subheader("💬 Ask Questions About the Document")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What is Article 14?"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Searching document..."):

                answer = answer_question(question)

            st.success("Answer")

            st.write(answer)

        else:

            st.warning("Please enter a question.")