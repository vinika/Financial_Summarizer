import os
import re
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter, Retry
import PyPDF2
from dotenv import load_dotenv
import streamlit as st
import matplotlib.pyplot as plt

# -------------------------------
# Load environment
# -------------------------------
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN is None:
    st.error("HF_TOKEN not found in .env")
    st.stop()

HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

SUMMARY_MODEL_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-cnn"
QA_MODEL_URL = "https://router.huggingface.co/hf-inference/models/deepset/roberta-base-squad2"

# A requests.Session with retries handles the two most common HF failure
# modes: transient network errors and "503 model is loading" cold starts.
def get_session():
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=2,          # 2s, 4s, 8s between retries
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["POST"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


SESSION = get_session()

# -------------------------------
# Functions
# -------------------------------

@st.cache_data(show_spinner=False)
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text once per unique file. Cached by file content hash."""
    from io import BytesIO
    reader = PyPDF2.PdfReader(BytesIO(file_bytes))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def chunk_text(text, chunk_size=3500, overlap=0):
    """Split text into chunks, breaking on whitespace where possible
    instead of mid-word, so the model gets cleaner input."""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # try to break at the last sentence/space boundary
            break_point = text.rfind(" ", start, end)
            if break_point != -1 and break_point > start:
                end = break_point
        chunks.append(text[start:end])
        start = end
    return chunks


def _call_summary_api(text_chunk: str, timeout=60):
    payload = {
        "inputs": text_chunk,
        "parameters": {"max_length": 150, "min_length": 40, "do_sample": False},
        "options": {"wait_for_model": True},  # avoids a hard 503 on cold start
    }
    try:
        response = SESSION.post(SUMMARY_MODEL_URL, headers=HEADERS, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.Timeout:
        return "[Timed out summarizing this section]"
    except requests.exceptions.RequestException as e:
        return f"[Error contacting summarization API: {e}]"

    if isinstance(data, dict) and "error" in data:
        return f"[API error: {data['error']}]"
    if isinstance(data, list) and len(data) > 0 and "summary_text" in data[0]:
        return data[0]["summary_text"]
    return "[Could not generate summary for this section]"


@st.cache_data(show_spinner=False)
def summarize_text_cached(text: str, max_chunks: int = 12) -> str:
    """
    Summarize large text using a map-reduce approach:
      1. Split into chunks and summarize them IN PARALLEL (this is the
         main speed fix - previously every chunk was a blocking,
         sequential network call).
      2. If the document is very long, cap the number of chunks sent
         (very large PDFs would otherwise mean dozens of API calls).
      3. Combine the chunk summaries and, if that combined text is
         still long, run one final summarization pass over it so the
         user gets a coherent summary rather than a list of
         disconnected paragraph summaries.
    """
    chunks = chunk_text(text)
    truncated = False
    if len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]
        truncated = True

    results = [None] * len(chunks)
    # Parallelize the API calls. HF free inference endpoints rate-limit,
    # so keep concurrency modest (4) rather than firing everything at once.
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_idx = {
            executor.submit(_call_summary_api, chunk): idx
            for idx, chunk in enumerate(chunks)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()

    combined = " ".join(r for r in results if r)

    # Second pass: condense the concatenated chunk summaries if long.
    if len(combined) > 3500:
        combined = _call_summary_api(combined[:3500])

    if truncated:
        combined += (
            f"\n\n_Note: this document was long, so only the first "
            f"{max_chunks} sections (~{max_chunks * 3500:,} characters) "
            f"were summarized to keep this fast._"
        )
    return combined


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "in", "of", "for",
    "to", "and", "did", "does", "how", "much", "many", "on", "by", "with",
    "this", "that", "from", "as", "at", "it", "its", "be", "do", "was", "which",
}


def _tokenize(s):
    return set(w for w in re.findall(r"[a-zA-Z']+", s.lower()) if w not in STOPWORDS and len(w) > 1)


def _retrieve_top_chunks(text, question, k=3, chunk_size=1200):
    """
    Lightweight retrieval: instead of blindly feeding the QA model the first
    4000 characters of the document (which for a 100+ page report is just
    the cover page/TOC), score every chunk by keyword overlap with the
    question and only send the model the chunks most likely to contain the
    answer. This is the fix for tables/answers that live deep in the PDF.
    """
    q_tokens = _tokenize(question)
    if not q_tokens:
        return [text[:chunk_size]]
    chunks = chunk_text(text, chunk_size=chunk_size)
    scored = [(len(q_tokens & _tokenize(c)), c) for c in chunks]
    scored.sort(key=lambda x: -x[0])
    top = [c for score, c in scored[:k] if score > 0]
    return top if top else [chunks[0]]


def _call_qa_api(context, question, timeout=30):
    payload = {
        "inputs": {"question": question, "context": context},
        "options": {"wait_for_model": True},
    }
    try:
        response = SESSION.post(QA_MODEL_URL, headers=HEADERS, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"answer": None, "score": 0.0, "error": str(e)}


def generate_insight(text, question, financial_context=None):
    """
    Finds the best-matching passages for the question (instead of always
    using the start of the document), asks the QA model on each candidate
    passage in parallel, and returns the answer with the highest confidence
    score. If a structured financial table is available and the question
    looks finance-related, that table is always included as a candidate
    passage so numeric questions can be answered from clean, aligned data
    rather than flattened prose.
    """
    candidates = _retrieve_top_chunks(text, question, k=3)

    finance_keywords = {"revenue", "sales", "profit", "income", "growth", "earnings", "eps", "assets", "margin"}
    if financial_context and (_tokenize(question) & finance_keywords):
        candidates.insert(0, financial_context)

    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as executor:
        futures = [executor.submit(_call_qa_api, c, question) for c in candidates]
        results = [f.result() for f in as_completed(futures)]

    valid = [r for r in results if r.get("answer")]
    if not valid:
        return "No confident answer found in the document. Try rephrasing the question."

    best = max(valid, key=lambda r: r.get("score", 0))
    confidence = best.get("score", 0)
    answer = best["answer"]
    if confidence < 0.15:
        return f"{answer}  \n*(Low confidence — double-check this against the source document.)*"
    return answer


REVENUE_LABELS = ["Total net sales", "Net sales", "Total revenue", "Total revenues", "Revenue", "Turnover"]
PROFIT_LABELS = ["Net income", "Net profit", "Profit for the year", "Profit attributable to"]

# Sections that typically contain a clean, multi-year summary table.
# Checked in order; first one found wins.
CANDIDATE_SECTIONS = [
    "Item 6. Selected Financial Data",
    "Selected Financial Data",
    "CONSOLIDATED STATEMENTS OF OPERATIONS",
    "Consolidated Statements of Income",
]


def _find_row_values(block, label):
    """Pull all numeric tokens from the single line starting with `label`."""
    line_match = re.search(rf"^{re.escape(label)}\b.*$", block, re.MULTILINE)
    if not line_match:
        return None
    values = re.findall(r"\$?\s*([\d,]+\.\d+|\d[\d,]*)", line_match.group(0))
    return [float(v.replace(",", "")) for v in values] if values else None


def extract_financial_numbers(text):
    """
    Anchors on a known financial-summary section (e.g. "Item 6. Selected
    Financial Data" or the consolidated income statement) instead of
    scanning the whole flattened document for the word "revenue" -- which
    previously matched unrelated numbers (page numbers, unrelated
    percentages, etc.) anywhere they happened to follow that word.
    Returns multi-year data plus the detected unit (millions/billions/
    thousands) so figures are actually interpretable.
    """
    result = {
        "unit": "unknown",
        "years": [],
        "revenue_by_year": {},
        "profit_by_year": {},
        "source_section": None,
    }

    block = None
    for heading in CANDIDATE_SECTIONS:
        matches = list(re.finditer(re.escape(heading), text, re.IGNORECASE))
        if matches:
            # last match = the actual section body; earlier matches are
            # usually just the table-of-contents entry
            block = text[matches[-1].start(): matches[-1].start() + 3000]
            result["source_section"] = heading
            break

    if block is None:
        # Fallback: no recognizable section heading found at all.
        return result

    unit_match = re.search(r"\(in\s+(millions|billions|thousands)", block, re.IGNORECASE)
    if unit_match:
        result["unit"] = unit_match.group(1).lower()

    year_match = re.search(r"((?:20\d{2}\s+){1,4}20\d{2})", block)
    years = [int(y) for y in year_match.group(1).split()] if year_match else []
    result["years"] = years

    for label in REVENUE_LABELS:
        values = _find_row_values(block, label)
        if values:
            result["revenue_by_year"] = dict(zip(years, values)) if years else {"latest": values[0]}
            break

    for label in PROFIT_LABELS:
        values = _find_row_values(block, label)
        if values:
            result["profit_by_year"] = dict(zip(years, values)) if years else {"latest": values[0]}
            break

    return result


def _yoy_growth(year_values):
    """Compute YoY growth % directly from the extracted multi-year totals,
    rather than scraping loose "growth"/"increase" mentions elsewhere in
    the document (which are often per-segment or per-product, not
    company-wide, and easy to misattribute)."""
    years_sorted = sorted(y for y in year_values if isinstance(y, int))
    growth = {}
    for i in range(1, len(years_sorted)):
        y0, y1 = years_sorted[i - 1], years_sorted[i]
        v0, v1 = year_values[y0], year_values[y1]
        if v0:
            growth[y1] = (v1 - v0) / v0 * 100
    return growth


def render_financial_numbers(financials):
    unit = financials["unit"]
    unit_label = f" ({unit})" if unit != "unknown" else " (units unknown — verify against source)"

    if not financials["revenue_by_year"] and not financials["profit_by_year"]:
        st.write("No clearly labeled financial summary table (e.g. 'Selected Financial Data') was found.")
        return

    if financials["source_section"]:
        st.caption(f"Source: \"{financials['source_section']}\" section")

    if financials["revenue_by_year"]:
        st.write(f"**Revenue{unit_label}:**", financials["revenue_by_year"])
    if financials["profit_by_year"]:
        st.write(f"**Net income / Profit{unit_label}:**", financials["profit_by_year"])


def plot_financial_numbers(financials):
    """
    Two separate plots, as revenue/profit (large currency values) and
    growth % (small percentage values) live on completely different
    scales -- plotting them together made the smaller series look like
    zero.
      Plot 1: Revenue vs Net income side-by-side bars, in $ Billions.
      Plot 2: YoY growth % for both, computed from the real multi-year data.
    """
    revenue = financials["revenue_by_year"]
    profit = financials["profit_by_year"]
    unit = financials["unit"]

    # scale to billions for a readable axis when we know the unit
    scale = {"millions": 1 / 1000, "billions": 1, "thousands": 1 / 1_000_000}.get(unit, None)

    years = sorted(set(y for y in list(revenue.keys()) + list(profit.keys()) if isinstance(y, int)))
    if len(years) < 1:
        st.write("Not enough multi-year data found to plot.")
        return

    # --- Plot 1: Totals ---
    if scale is not None:
        rev_vals = [revenue.get(y, 0) * scale for y in years]
        profit_vals = [profit.get(y, 0) * scale for y in years]
        ylabel = "USD (Billions)"
    else:
        rev_vals = [revenue.get(y, 0) for y in years]
        profit_vals = [profit.get(y, 0) for y in years]
        ylabel = f"Value ({unit})"

    x = range(len(years))
    width = 0.35
    fig1, ax1 = plt.subplots()
    ax1.bar([i - width / 2 for i in x], rev_vals, width, label="Revenue", color="skyblue")
    ax1.bar([i + width / 2 for i in x], profit_vals, width, label="Net income", color="orange")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(years)
    ax1.set_ylabel(ylabel)
    ax1.set_title("Revenue vs. Net Income by Year")
    ax1.legend()
    st.pyplot(fig1)

    # --- Plot 2: YoY growth % ---
    rev_growth = _yoy_growth(revenue)
    profit_growth = _yoy_growth(profit)
    growth_years = sorted(set(list(rev_growth.keys()) + list(profit_growth.keys())))

    if growth_years:
        fig2, ax2 = plt.subplots()
        x2 = range(len(growth_years))
        ax2.bar([i - width / 2 for i in x2], [rev_growth.get(y, 0) for y in growth_years], width,
                label="Revenue growth", color="seagreen")
        ax2.bar([i + width / 2 for i in x2], [profit_growth.get(y, 0) for y in growth_years], width,
                label="Net income growth", color="salmon")
        ax2.axhline(0, color="gray", linewidth=0.8)
        ax2.set_xticks(list(x2))
        ax2.set_xticklabels(growth_years)
        ax2.set_ylabel("YoY Growth (%)")
        ax2.set_title("Year-over-Year Growth")
        ax2.legend()
        st.pyplot(fig2)
    else:
        st.write("Not enough consecutive years of data to compute growth.")


# -------------------------------
# Streamlit UI
# -------------------------------

st.set_page_config(page_title="Financial Report Summarizer", page_icon="💹")
st.title("💹 Financial Report Summarizer & Insight Generator")

uploaded_file = st.file_uploader("Upload your financial report PDF", type="pdf")

if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    with st.spinner("Extracting text from PDF..."):
        report_text = extract_text_from_pdf(file_bytes)

    if not report_text.strip():
        st.warning("No extractable text found in this PDF (it may be a scanned image). Try a text-based PDF.")
        st.stop()

    st.caption(f"Extracted {len(report_text):,} characters from the PDF.")

    max_chunks = st.slider(
        "Max sections to summarize (lower = faster, higher = more thorough)",
        min_value=3, max_value=25, value=8,
    )

    st.subheader("📄 Summary")
    if st.button("Generate summary"):
        start = time.time()
        with st.spinner("Generating summary... running sections in parallel"):
            summary = summarize_text_cached(report_text, max_chunks=max_chunks)
        st.write(summary)
        st.caption(f"Done in {time.time() - start:.1f}s")

    financials = extract_financial_numbers(report_text)
    financial_context_str = None
    if financials["revenue_by_year"] or financials["profit_by_year"]:
        financial_context_str = (
            f"Revenue by year: {financials['revenue_by_year']} "
            f"(unit: {financials['unit']}). "
            f"Net income by year: {financials['profit_by_year']} "
            f"(unit: {financials['unit']})."
        )

    st.subheader("💡 Ask a question")
    question = st.text_input("Enter a question about the report")
    if question:
        with st.spinner("Finding answer..."):
            insight = generate_insight(report_text, question, financial_context=financial_context_str)
        st.write(insight)

    st.subheader("📊 Extracted Financial Numbers")
    render_financial_numbers(financials)
    plot_financial_numbers(financials)