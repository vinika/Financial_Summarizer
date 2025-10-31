# Financial Summarizer & Insight Generator

## Overview
This project is a **Python-based tool** that extracts, summarizes, and analyzes financial reports (like 10-Ks). It generates **layman-readable summaries**, extracts key financial numbers (Revenue, Profit, Growth), plots financial KPIs, and supports **question-answering** on the report content.

Designed for **financial analysts, investors, or anyone interested in quickly understanding complex financial reports**.

##Dataset:
Data Source: https://s2.q4cdn.com/470004039/files/doc_financials/2018/q4/10-K-2018-%28As-Filed%29.pdf?utm_source=chatgpt.com

---

## Features
- **Topic-Based Summarization**  
  Summarizes key sections of a financial report:
  - Business Overview
  - Risk Factors
  - Selected Financial Data
  - Management’s Discussion & Analysis (MD&A)
  - Financial Statements
  - Legal Proceedings (Top 5)

- **Financial Numbers Extraction**  
  Extracts Revenue, Profit, and Growth, with **unit detection** (thousands/millions USD) and **layman-readable formatting**.

- **Financial Charts**  
  Visualizes Revenue, Profit, and Growth using **console-friendly plots**.

- **Q&A System**  
  Ask questions about the report and receive answers based on relevant sections.

- **Supports PDF Reports**  
  Works with any standard 10-K or similar financial PDF documents.

---

## Setup

### 1. Clone the repository
```
bash
git clone https://github.com/your-username/FinancialSummarizer.git
cd FinancialSummarizer
```
###2. Create a virtual environment
```
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```
###3. Install dependencies
```
pip install -r requirements.txt
```
###4. Set up Hugging Face API Token
Create a .env file in the project root:
```
HF_TOKEN=your_huggingface_api_token
```
##Usage

Run the main Python script:
```
python financial_summarizer_console.py
```
1. Enter the path to your PDF report.
2. The program will:
    * Summarize each section
    * Extract and display key financial numbers
    * Plot Revenue, Profit, and Growth
3. Optionally, ask questions about the report in natural language.

##Example Outputs
###Topic-Based Summary
```text
--- Business Overview ---
Company XYZ is a global retailer operating in 20 countries...
--- Risk Factors ---
The company faces risks related to currency fluctuations...
--- Selected Financial Data ---
Revenue: $29,000 USD (thousands)
Profit: $59,531,000 USD (thousands)
Growth: 3.2%
```
###Financial Charts

Revenue & Growth Chart
![Revenue & Growth Chart](docs/revenue_growth_example.png)

Profit Chart

![Profit Chart](docs/profit_example.png)

```text
Charts are displayed using matplotlib in PyCharm or console.
```
###Q&A Example
```text
Question: What are the key risks for the company?
Answer: The company faces risks related to currency fluctuations, supply chain disruptions, and regulatory changes...
```

##File Structure
```
FinancialSummarizer/
├── .gitignore
├── README.md
├── requirements.txt
├── .env
├── financial_summarizer_console.py
├── venv/
└── sample_reports/
    └── example_10K.pdf
```
##Notes

* Ensure your Hugging Face API token has read access for inference.
* Designed to be extensible: you can add more topics, models, or report types.
* Plots are console-friendly and work in PyCharm or terminal.

##License

```text
MIT License

Copyright (c) 2025 Vinika Gupta

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

