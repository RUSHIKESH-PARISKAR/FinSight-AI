# 📊 FinSight AI: Financial Report Analyzer

A Generative AI app that reads financial report PDFs and explains them in simple terms.
Built with Python, Streamlit and Google Gemini.

**Developed by: Rushikesh Pariskar**

## Features
- **Analyzer:** AI summary with page numbers, questions about the report (RAG),
  financial ratios, charts and risk warnings
- **Assistant:** chatbot for finance questions, guidance and app help, with diagrams
- **Calculators:** SIP, loan EMI and compound interest

## How it works
1. PyMuPDF extracts text from the PDF.
2. For questions, the text is split into chunks and the most relevant ones are
   found using Gemini embeddings.
3. Gemini writes answers and extracts figures.
4. Python calculates the ratios.

## Tech stack
Python, Streamlit, PyMuPDF, Google Gemini API, NumPy, Pandas

## Setup
1. Download or clone this repository.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Create a file named `.env` containing your key from Google AI Studio:
   ```
   GEMINI_API_KEY=your_key_here
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```

## Limitations
- Scanned PDFs are not supported.
- AI answers and extracted figures can be wrong, so check them against the report.
- The free API tier has usage limits.
- Use only public reports, as free-tier data may be used to improve Google's products.

This project is for learning and is not investment advice.
