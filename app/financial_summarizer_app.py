import os
import requests
import PyPDF2
from dotenv import load_dotenv
import streamlit as st
import re
import matplotlib.pyplot as plt

# -------------------------------
# Load environment
# -------------------------------
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    st.error("HF_TOKEN not found in .env")
headers = {"Authorization": f"Bearer {HF_TOKEN}"}


# -------------------------------
# Functions
# -------------------------------

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


def chunk_text(text, chunk_size=3000):
    """Split text into chunks of chunk_size characters."""
    for i in range(0, len(text), chunk_size):
        yield text[i:i + chunk_size]


def summarize_chunk(text_chunk):
    """Summarize a single chunk safely."""
    API_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
    payload = {"inputs": text_chunk}
    response = requests.post(API_URL, headers=headers, json=payload)
    data = response.json()

    # Check for errors
    if isinstance(data, dict) and "error" in data:
        return "Error: " + data["error"]
    elif isinstance(data, list) and len(data) > 0 and "summary_text" in data[0]:
        return data[0]["summary_text"]
    else:
        return "Error: Could not generate summary."


def summarize_text(text):
    """Summarize large text by chunks and combine results."""
    summaries = []
    for chunk in chunk_text(text):
        summaries.append(summarize_chunk(chunk))
    return " ".join(summaries)


def generate_insight(text, question):
    API_URL = "https://api-inference.huggingface.co/models/deepset/roberta-base-squad2"
    payload = {"inputs": {"question": question, "context": text[:4000]}}
    response = requests.post(API_URL, headers=headers, json=payload)
    result = response.json()
    return result.get("answer", "No clear answer found.")


def extract_financial_numbers(text):
    numbers = {}
    revenue = re.findall(r"(?:revenue|turnover)[^\d]*(\d[\d,\.]*)", text, re.IGNORECASE)
    profit = re.findall(r"(?:profit|net income)[^\d]*(\d[\d,\.]*)", text, re.IGNORECASE)
    growth = re.findall(r"(?:growth|increase)[^\d]*(\d+\.?\d*)\s?%", text, re.IGNORECASE)

    numbers["Revenue"] = revenue[0] if revenue else "N/A"
    numbers["Profit"] = profit[0] if profit else "N/A"
    numbers["Growth (%)"] = growth[0] if growth else "N/A"
    return numbers


def plot_financial_numbers(numbers):
    labels = []
    values = []
    for key, val in numbers.items():
        try:
            values.append(float(val.replace(",", "")))
            labels.append(key)
        except:
            continue
    if values:
        fig, ax = plt.subplots()
        ax.bar(labels, values, color=['skyblue', 'orange', 'green'])
        ax.set_title("Financial KPIs")
        st.pyplot(fig)
    else:
        st.write("No numeric financial data found to plot.")


# -------------------------------
# Streamlit UI
# -------------------------------

st.title("💹 Financial Report Summarizer & Insight Generator")

uploaded_file = st.file_uploader("Upload your financial report PDF", type="pdf")
if uploaded_file:
    report_text = extract_text_from_pdf(uploaded_file)

    st.subheader("📄 Summary")
    with st.spinner("Generating summary... This may take a while for large PDFs"):
        summary = summarize_text(report_text)
    st.write(summary)

    st.subheader("💡 Ask a question")
    question = st.text_input("Enter a question about the report")
    if question:
        insight = generate_insight(report_text, question)
        st.write(insight)

    st.subheader("📊 Extracted Financial Numbers")
    numbers = extract_financial_numbers(report_text)
    st.write(numbers)

    plot_financial_numbers(numbers)
