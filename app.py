import base64
import html
import re
import json

import numpy as np
import pandas as pd
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import calculators

load_dotenv()
MODEL = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Financial Report Analyzer", page_icon="📊", layout="wide")


CSS = """
<style>
.stApp {background: linear-gradient(180deg, #eef3ff 0%, #ffffff 420px);}
[data-testid="stSidebar"] {background: #14213d;}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {color: #ffffff;}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button p {color: #14213d;}
.banner {width: 100%; border-radius: 16px; margin-bottom: 1rem;}
.card {border-radius: 14px; padding: 1.2rem; min-height: 150px; color: #14213d;}
[data-testid="stMetric"] {background: #ffffff; border-left: 6px solid #f4a300;
    border-radius: 10px; padding: 1rem; box-shadow: 0 2px 10px #14213d1a;}
[data-testid="stSidebar"] [role="radiogroup"] p {font-size: 1.35rem;}
[data-testid="stSidebar"] h2 {zoom: 1.1;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"]:has(+ [role="radiogroup"]) p {font-size: 1.7rem; font-weight: 700;}
</style>
"""

BANNER = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 220">
<rect width="900" height="220" fill="#14213d"/>
<g font-family="Arial, sans-serif" fill="#ffffff">
<text x="40" y="100" font-size="34" font-weight="bold">AI Financial Report Analyzer</text>
<text x="40" y="140" font-size="18" fill="#b8c7ee">Summaries, answers and ratios from your PDF</text>
</g>
<g fill="#2ec4b6">
<rect x="620" y="140" width="40" height="50" rx="4"/>
<rect x="680" y="115" width="40" height="75" rx="4"/>
<rect x="740" y="90" width="40" height="100" rx="4"/>
<rect x="800" y="60" width="40" height="130" rx="4"/>
</g>
<polyline points="640,115 700,85 760,65 820,30" fill="none" stroke="#f4a300" stroke-width="6"/>
<circle cx="820" cy="30" r="9" fill="#f4a300"/>
</svg>"""


@st.cache_resource
def get_client():
    return genai.Client()


def ask(prompt, config=None):
    return get_client().models.generate_content(
        model=MODEL, contents=prompt, config=config
    ).text


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 50):
        batch = [types.Content(parts=[types.Part(text=t)]) for t in texts[i:i + 50]]
        result = get_client().models.embed_content(model="gemini-embedding-2", contents=batch)
        vectors += [e.values for e in result.embeddings]
    return np.array(vectors)


def divide(a, b, scale=1):
    return a / b * scale if a is not None and b else None


def pick(calculated, reported):
    return calculated if calculated is not None else reported


def ratios(d):
    return {
        "Net margin %": divide(d.get("net_profit"), d.get("revenue"), 100),
        "ROE %": divide(d.get("net_profit"), d.get("equity"), 100),
        "Current ratio": pick(
            divide(d.get("current_assets"), d.get("current_liabilities")),
            d.get("reported_current_ratio")),
        "Debt to equity": pick(
            divide(d.get("long_term_debt"), d.get("equity")),
            d.get("reported_debt_equity")),
    }


def extract_figures(text):
    keys = ["revenue", "net_profit", "current_assets", "current_liabilities",
            "long_term_debt", "equity", "operating_cash_flow",
            "reported_current_ratio", "reported_debt_equity"]
    template = json.dumps({"current": dict.fromkeys(keys), "previous": dict.fromkeys(keys)})
    prompt = (
        "Fill this JSON template from the report. Keep the same keys. current is "
        "the latest year. Use plain numbers without commas. Equity means total "
        "shareholders' equity. Do not use total debt as long_term_debt. "
        f"Use null only if a figure is absent.\n{template}\n\nReport:\n{text}"
    )
    return json.loads(ask(prompt, {"response_mime_type": "application/json"}))


SUPPORT = """You are the friendly assistant of the AI Financial Report Analyzer app.
You help with general questions, financial concepts, and suggestions to improve
finances, a business or a project. Ask for missing details before advising.
Give general education, not personal buy or sell recommendations, and suggest a
qualified adviser for major money, tax or legal decisions. Say when you are unsure;
you have no live market data.
Customer support facts: upload a text-based PDF in the sidebar (scanned PDFs are
not supported); then use the Summary, Ask the report, and Ratios and risks tabs.
Error 503 means the AI is busy, so try again. Error 429 means the free limit was
reached, so wait. You cannot contact staff or change accounts. For other problems,
tell the user to contact the project developer. Do not invent app features."""


DIAGRAMS = """
Never draw ASCII art and never say you cannot show images. When a picture helps,
add a diagram. For a candlestick, use one block per candle, with realistic prices:
```candle
{"name": "Hammer", "open": 90, "high": 97, "low": 70, "close": 96}
```
A green (bullish) candle has close above open; a red one has close below open.
For any finance picture, chart or infographic you are asked to create,
and other diagrams, use a ```svg block: viewBox="0 0 600 350", white background,
large clear labels, no overlapping text."""


def candle_svg(c):
    o, h, l, cl = (float(c[k]) for k in ("open", "high", "low", "close"))

    def y(value):
        return 60 + (h - value) / ((h - l) or 1) * 300

    color = "#3aaa5c" if cl >= o else "#e5484d"
    top, bottom = y(max(o, cl)), y(min(o, cl))
    labels = [("High", y(h)), ("Open", y(o)), ("Close", y(cl)), ("Low", y(l))]
    parts, used = [], []
    for text, pos in sorted(labels, key=lambda item: item[1]):
        place = max(pos, used[-1] + 22) if used else pos
        used.append(place)
        parts.append(f'<path d="M300 {pos} L380 {place}" stroke="#222" stroke-width="2"/>'
                     f'<text x="390" y="{place + 6}">{text}</text>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 420" '
            'font-family="Arial" font-size="18" font-weight="bold">'
            '<rect width="600" height="420" fill="#fff"/>'
            f'<text x="260" y="30" text-anchor="middle">{html.escape(str(c.get("name", "")))}</text>'
            f'<path d="M260 {y(h)} V{y(l)}" stroke="{color}" stroke-width="6"/>'
            f'<rect x="225" y="{top}" width="70" height="{max(bottom - top, 4)}" fill="{color}"/>'
            f'<text x="200" y="{(top + bottom) / 2 + 6}" text-anchor="end">Body</text>'
            f'<text x="200" y="{(bottom + y(l)) / 2 + 6}" text-anchor="end">Lower shadow</text>'
            + "".join(parts) + "</svg>")


def show(text):
    pieces = re.split(r"```(candle|svg)\s*\n(.*?)```", text, flags=re.S)
    st.markdown(pieces[0])
    for kind, body, after in zip(pieces[1::3], pieces[2::3], pieces[3::3]):
        try:
            svg = candle_svg(json.loads(body)) if kind == "candle" else body.strip()
            data = base64.b64encode(svg.encode()).decode()
            st.markdown(f'<img alt="diagram" style="width:100%;max-width:600px" '
                        f'src="data:image/svg+xml;base64,{data}">', unsafe_allow_html=True)
        except (ValueError, KeyError, TypeError):
            st.caption("The diagram could not be drawn. Please ask again.")
        st.markdown(after)


def assistant():
    st.subheader("🤖 AI assistant")
    st.caption("General guidance only. Do not share passwords or bank details.")
    chat = st.session_state.setdefault("bot", [])
    if st.button("Clear chat"):
        chat.clear()
    for message in chat:
        with st.chat_message(message["role"]):
            show(message["text"])
    question = st.chat_input("Ask about finance, this app or anything else")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    talk = "\n".join(f'{m["role"]}: {m["text"]}' for m in chat[-10:])
    summary = st.session_state.get("summary", "No report summary yet.")
    try:
        with st.spinner("Thinking..."):
            answer = ask(f"Report summary:\n{summary}\n\nChat so far:\n{talk}\n"
                         f"user: {question}", {"system_instruction": SUPPORT + DIAGRAMS})
        chat += [{"role": "user", "text": question},
                 {"role": "assistant", "text": answer}]
        with st.chat_message("assistant"):
            show(answer)
    except Exception as e:
        st.error(f"Gemini error: {e}")


st.markdown(CSS, unsafe_allow_html=True)
image = base64.b64encode(BANNER.encode()).decode()
st.markdown(f'<img class="banner" alt="AI Financial Report Analyzer" '
            f'src="data:image/svg+xml;base64,{image}">', unsafe_allow_html=True)

with st.sidebar:
    mode = st.radio("🛠️ Tools", ["📊 Analyzer", "🤖 Assistant", "🧮 Calculators"])
    st.header("Your report")
    file = st.file_uploader("Upload a PDF", type="pdf")
    st.caption("Check figures against the original report. Not investment advice.")

current_id = file.file_id if file else None
if st.session_state.get("file_id") != current_id:
    for name in ["summary", "history", "vectors", "figures"]:
        st.session_state.pop(name, None)
    st.session_state.file_id = current_id

if mode == "🧮 Calculators":
    calculators()
    st.stop()

if mode == "🤖 Assistant":
    assistant()
    st.stop()

if not file:
    st.info("Upload a financial report in the sidebar to begin.")
    cards = [("📝", "Summary", "Key results and risks with page numbers.", "#d9f5f2"),
             ("💬", "Ask the report", "Type a question and get an answer.", "#fff0cc"),
             ("📈", "Ratios and risks", "Charts and warning signs.", "#ffe0e0")]
    for column, (icon, title, text, color) in zip(st.columns(3), cards):
        column.markdown(f'<div class="card" style="background:{color}">'
                        f'<h2>{icon}</h2><b>{title}</b><br>{text}</div>',
                        unsafe_allow_html=True)
    st.stop()

doc = pymupdf.open(stream=file.getvalue(), filetype="pdf")
pages = [page.get_text() for page in doc]
full_text = "\n".join(f"[Page {i}]\n{p}" for i, p in enumerate(pages, 1))

if not any(p.strip() for p in pages):
    st.error("No text found. This looks like a scanned PDF. Upload one with selectable text.")
    st.stop()

st.sidebar.success(f"Read {len(pages)} pages")

summary_tab, chat_tab, ratio_tab, text_tab = st.tabs(
    ["📝 Summary", "💬 Ask the report", "📈 Ratios and risks", "📄 Extracted text"])

with summary_tab:
    if st.button("Generate summary", type="primary"):
        try:
            with st.spinner("Summarizing..."):
                st.session_state.summary = ask(
                    "Summarize this financial report under these headings: Revenue, "
                    "Profit, Debt, Cash Flow, Key Risks. Compare with the previous "
                    "year and give page numbers. If something is missing, say so.\n\n"
                    + full_text)
        except Exception as e:
            st.error(f"Gemini error: {e}")
    if "summary" in st.session_state:
        st.markdown(st.session_state.summary)
        st.download_button("Download summary", st.session_state.summary, "summary.md")

with chat_tab:
    history = st.session_state.setdefault("history", [])
    with st.form("ask_form", clear_on_submit=True):
        question = st.text_input("Your question")
        sent = st.form_submit_button("Ask")
    if sent and question.strip():
        chunks = [f"[Page {n}] {p[i:i + 1500]}"
                  for n, p in enumerate(pages, 1)
                  for i in range(0, len(p), 1200)]
        try:
            with st.spinner("Searching the report..."):
                if "vectors" not in st.session_state:
                    st.session_state.vectors = embed(chunks)
                scores = st.session_state.vectors @ embed([question])[0]
                context = "\n\n".join(chunks[i] for i in np.argsort(scores)[::-1][:4])
                answer = ask(
                    "Answer using only this context and give page numbers. If the "
                    f"answer isn't there, say so.\n\nContext:\n{context}\n\n"
                    f"Question: {question}")
            history.insert(0, (question, answer))
        except Exception as e:
            st.error(f"Gemini error: {e}")
    for q, a in history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.markdown(a)

with ratio_tab:
    if st.button("Analyze ratios", type="primary"):
        try:
            with st.spinner("Extracting figures..."):
                st.session_state.figures = extract_figures(full_text)
        except Exception as e:
            st.error(f"Could not extract figures: {e}")
    if "figures" in st.session_state:
        try:
            now = st.session_state.figures["current"]
            old = st.session_state.figures["previous"]
            table = pd.DataFrame(
                {"Previous": ratios(old), "Current": ratios(now)}, dtype=float)

            columns = st.columns(len(table))
            for column, (name, row) in zip(columns, table.iterrows()):
                value, change = row["Current"], row["Current"] - row["Previous"]
                column.metric(
                    name,
                    "Not available" if pd.isna(value) else f"{value:.2f}",
                    None if pd.isna(change) else f"{change:+.2f}",
                    delta_color="inverse" if name == "Debt to equity" else "normal")

            change = table["Current"] - table["Previous"]
            if change["Net margin %"] < 0:
                st.warning("Net margin has fallen")
            if change["Debt to equity"] > 0:
                st.warning("Debt has risen relative to equity")
            cash_now = now.get("operating_cash_flow")
            cash_old = old.get("operating_cash_flow")
            if None not in (cash_now, cash_old) and cash_now < cash_old:
                st.warning("Operating cash flow has fallen")

            st.bar_chart(table, stack=False, color=["#2ec4b6", "#f4a300"])
            st.subheader("Extracted figures")
            st.dataframe(pd.DataFrame({"Previous": old, "Current": now}))
        except (TypeError, KeyError, AttributeError) as e:
            st.error(f"The figures came back in an unexpected form ({e}). Click Analyze ratios again.")

with text_tab:
    number = st.number_input("Page", 1, len(pages), 1)
    st.text(pages[number - 1])