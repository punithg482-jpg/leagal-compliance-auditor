from agents.parser import read_pdf
from agents.retriever import create_vector_store
from agents.analyzer import analyze_document


def run_compliance_workflow(pdf_path):

    # Read PDF
    text = read_pdf(pdf_path)

    # Create Vector Store
    create_vector_store(text)

    # Generate Compliance Report
    report = analyze_document(text)

    return report