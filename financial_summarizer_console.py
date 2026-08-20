import os, re, requests, PyPDF2
from dotenv import load_dotenv
import matplotlib.pyplot as plt

# -------------------------------
# Load Hugging Face token
# -------------------------------
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN not found in .env!")
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}


# -------------------------------
# PDF extraction
# -------------------------------
def extract_text_from_pdf(file_path):
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text


# -------------------------------
# Section splitting
# -------------------------------
def split_sections(text):
    sections = {}
    sections["Business Overview"] = re.search(
        r"(?i)business overview(.*?)(?:risk factors|selected financial data|md&a|management's discussion|$)", text,
        re.DOTALL)
    sections["Risk Factors"] = re.search(
        r"(?i)risk factors(.*?)(?:selected financial data|md&a|management's discussion|$)", text, re.DOTALL)
    sections["Selected Financial Data"] = re.search(
        r"(?i)selected financial data(.*?)(?:md&a|management's discussion|$)", text, re.DOTALL)
    sections["MD&A"] = re.search(
        r"(?i)(management's discussion and analysis|md&a)(.*?)(?:financial statements|legal proceedings|$)", text,
        re.DOTALL)
    sections["Financial Statements"] = re.search(r"(?i)financial statements(.*?)(?:legal proceedings|$)", text,
                                                 re.DOTALL)
    sections["Legal Proceedings"] = re.search(r"(?i)legal proceedings(.*)", text, re.DOTALL)
    for k, v in sections.items():
        sections[k] = v.group(1).strip() if v else "Not found in this report"
    return sections


# -------------------------------
# Summarization
# -------------------------------
def summarize_section(text, model="facebook/bart-large-cnn"):
    chunk_size = 3000
    summaries = []
    for i in range(0, len(text), chunk_size):
        payload = {"inputs": text[i:i + chunk_size]}
        resp = requests.post(f"https://router.huggingface.co/hf-inference/models/{model}", headers=HEADERS, json=payload)
        data = resp.json()
        if isinstance(data, list) and "summary_text" in data[0]:
            summaries.append(data[0]["summary_text"])
        else:
            summaries.append("Could not summarize this chunk.")
    return " ".join(summaries)


# -------------------------------
# Financial numbers extraction (layman-friendly)
# -------------------------------
def detect_financial_unit(text):
    sample = text[:2000].lower()
    if "in millions" in sample:
        return 1_000_000, "USD (millions)"
    elif "in thousands" in sample:
        return 1_000, "USD (thousands)"
    else:
        return 1, "USD"


def extract_financial_numbers_readable(text):
    multiplier, unit_label = detect_financial_unit(text)
    numbers = {}

    revenue = re.findall(r"(?:revenue|turnover)[^\d]*(\d[\d,\.]*)", text, re.IGNORECASE)
    profit = re.findall(r"(?:profit|net income)[^\d]*(\d[\d,\.]*)", text, re.IGNORECASE)
    growth = re.findall(r"(?:growth|increase)[^\d]*(\d+\.?\d*)\s?%", text, re.IGNORECASE)

    def format_number(val):
        try:
            return int(float(val.replace(",", "")) * multiplier)
        except:
            return None

    numbers["Revenue"] = format_number(revenue[0]) if revenue else None
    numbers["Profit"] = format_number(profit[0]) if profit else None
    numbers["Growth (%)"] = float(growth[0]) if growth else None
    numbers["Unit"] = unit_label
    return numbers


# -------------------------------
# Plotting
# -------------------------------
def plot_financial_numbers(numbers):
    labels, values = [], []
    for key in ["Revenue", "Growth (%)"]:
        val = numbers.get(key)
        if val is not None:
            labels.append(key)
            values.append(val)

    if values:
        plt.figure(figsize=(6, 4))
        plt.bar(labels, values, color=['skyblue', 'green'])
        plt.title(f"Financial KPIs ({numbers.get('Unit')})")
        plt.ylabel("Amount")
        plt.show()

    # Separate Profit plot if exists
    if numbers.get("Profit") is not None:
        plt.figure(figsize=(4, 4))
        plt.bar(["Profit"], [numbers["Profit"]], color='orange')
        plt.title(f"Profit ({numbers.get('Unit')})")
        plt.ylabel("Amount")
        plt.show()


# -------------------------------
# Q&A
# -------------------------------
def answer_question(sections, question):
    question_lower = question.lower()
    section_key = None
    for k in sections.keys():
        if any(word in question_lower for word in k.lower().split()):
            section_key = k
            break
    if not section_key:
        section_key = "MD&A"
    context = sections[section_key][:4000]
    payload = {"inputs": {"question": question, "context": context}}
    resp = requests.post("https://router.huggingface.co/hf-inference/models/deepset/roberta-base-squad2", headers=HEADERS,
                         json=payload)
    data = resp.json()
    return data.get("answer", "No clear answer found.")


# -------------------------------
# Main program
# -------------------------------
if __name__ == "__main__":
    pdf_path = input("Enter PDF path: ").strip()
    text = extract_text_from_pdf(pdf_path)
    sections = split_sections(text)

    print("\n===== Topic-Based Summary =====")
    for k, v in sections.items():
        print(f"\n--- {k} ---")
        print(summarize_section(v))

    numbers = extract_financial_numbers_readable(text)
    print("\n===== Financial Numbers =====")
    for k in ["Revenue", "Profit", "Growth (%)"]:
        val = numbers.get(k)
        if val is not None:
            if k != "Growth (%)":
                print(f"{k}: ${val:,} {numbers['Unit']}")
            else:
                print(f"{k}: {val}%")
        else:
            print(f"{k}: N/A")

    plot_financial_numbers(numbers)

    question = input("\nAsk a question about the report: ").strip()
    print("\nAnswer:")
    print(answer_question(sections, question))
