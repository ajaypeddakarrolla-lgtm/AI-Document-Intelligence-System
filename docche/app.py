"""
AI Document Intelligence System
================================
A powerful, multi-feature document analysis tool built with Streamlit.
Features:
  - Spelling & Grammar checking with auto-correct suggestions
  - Conflict Detection between two documents
  - Flowchart Generation from process-based text
  - Smart Summarization (BART/T5)
  - Keyword Extraction
  - Document Insights Panel
"""

import re
import math
import warnings
from collections import Counter

import streamlit as st
from streamlit import session_state as ss

# ── Third-party imports ──────────────────────────────────────────────────────
import torch
import spacy
import graphviz
import language_tool_python
from PyPDF2 import PdfReader
from docx import Document
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & GLOBAL STYLES
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Document Intelligence System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #E8E8F0;
}
.stApp {
    background: #0D0E1A;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1200px;
}

/* ── Header ── */
.hero-header {
    text-align: center;
    padding: 3rem 1rem 2rem;
    position: relative;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 600px; height: 300px;
    background: radial-gradient(ellipse, rgba(99,102,241,0.18) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #A5B4FC 0%, #818CF8 40%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}
.hero-sub {
    font-size: 1rem;
    font-weight: 300;
    color: #9094B8;
    letter-spacing: 0.04em;
}

/* ── Upload Zone ── */
[data-testid="stFileUploader"] {
    border: 1.5px dashed #2E3058 !important;
    border-radius: 16px !important;
    background: #13152A !important;
    padding: 1rem !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #6366F1 !important;
}

/* ── Tab Bar ── */
[data-baseweb="tab-list"] {
    background: #13152A !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid #1E2040 !important;
}
[data-baseweb="tab"] {
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    color: #6B6F99 !important;
    transition: all 0.2s !important;
    padding: 0.45rem 1.1rem !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: #6366F1 !important;
    color: #fff !important;
}

/* ── Cards ── */
.doc-card {
    background: #13152A;
    border: 1px solid #1E2040;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.insight-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 1rem;
    margin: 1rem 0;
}
.insight-card {
    background: #181A30;
    border: 1px solid #242650;
    border-radius: 12px;
    padding: 1.1rem;
    text-align: center;
}
.insight-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #A5B4FC;
}
.insight-label {
    font-size: 0.75rem;
    color: #6B6F99;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

/* ── Conflict Cards ── */
.conflict-card {
    background: linear-gradient(135deg, #1A1030 0%, #130F28 100%);
    border: 1px solid #3B2A6E;
    border-left: 4px solid #9333EA;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.conflict-badge {
    display: inline-block;
    background: #3B2A6E;
    color: #C084FC;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 10px;
    border-radius: 999px;
    letter-spacing: 0.06em;
    margin-bottom: 0.7rem;
}
.sent-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
}
.sent-doc1 { color: #60A5FA; }
.sent-doc2 { color: #34D399; }
.sent-text { font-size: 0.92rem; color: #CBD5E1; line-height: 1.55; }

/* ── Grammar Cards ── */
.err-card {
    background: #16101A;
    border: 1px solid #2E1A40;
    border-left: 4px solid #F472B6;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
}
.err-original { color: #FDA4AF; font-size: 0.9rem; margin-bottom: 0.3rem; }
.err-context  { color: #9094B8; font-size: 0.8rem; font-style: italic; }
.suggestion-pill {
    display: inline-block;
    background: #1C2A1C;
    border: 1px solid #166534;
    color: #4ADE80;
    font-size: 0.78rem;
    padding: 2px 10px;
    border-radius: 999px;
    margin: 2px;
}

/* ── Keyword Tags ── */
.keyword-cloud {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.8rem 0;
}
.kw-tag {
    background: #1E2240;
    border: 1px solid #3B4080;
    color: #A5B4FC;
    font-size: 0.82rem;
    padding: 4px 14px;
    border-radius: 999px;
}
.kw-tag-hi {
    background: #2D1B69;
    border: 1px solid #6366F1;
    color: #C7D2FE;
    font-weight: 600;
}

/* ── Summary Block ── */
.summary-bullet {
    display: flex;
    gap: 0.7rem;
    align-items: flex-start;
    margin-bottom: 0.65rem;
}
.bullet-dot {
    width: 8px; height: 8px;
    background: #6366F1;
    border-radius: 50%;
    flex-shrink: 0;
    margin-top: 0.45rem;
}
.bullet-text { font-size: 0.93rem; color: #CBD5E1; line-height: 1.6; }

/* ── Alerts ── */
.ai-success {
    background: #0D2318;
    border: 1px solid #166534;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    color: #4ADE80;
    margin: 0.6rem 0;
}
.ai-warn {
    background: #1A1206;
    border: 1px solid #92400E;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    color: #FCD34D;
    margin: 0.6rem 0;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6366F1, #8B5CF6) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.55rem 1.4rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── Misc ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #A5B4FC;
    margin-bottom: 0.8rem;
    letter-spacing: -0.01em;
}
.divider { border-top: 1px solid #1E2040; margin: 1.2rem 0; }
.freq-bar-wrap { margin: 0.4rem 0; }
.freq-label { font-size: 0.82rem; color: #9094B8; margin-bottom: 2px; }
.freq-bar-bg {
    background: #1E2040;
    border-radius: 999px;
    height: 7px;
    width: 100%;
}
.freq-bar-fill {
    background: linear-gradient(90deg, #6366F1, #A78BFA);
    border-radius: 999px;
    height: 7px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading NLP models — this only happens once…")
def load_all_models():
    """Load and cache every heavy model/resource at startup."""
    # Contradiction detection (NLI)
    contradiction_model = pipeline(
        "text-classification",
        model="facebook/bart-large-mnli",
        device=0 if torch.cuda.is_available() else -1,
    )
    # Sentence embeddings for semantic similarity
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    # Summarisation
    summarizer = pipeline(
        "summarization",
        model="facebook/bart-large-cnn",
        device=0 if torch.cuda.is_available() else -1,
    )
    # Grammar/spell checker
    grammar_tool = language_tool_python.LanguageTool("en-US")
    # spaCy for sentence splitting & NER
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
        nlp = spacy.load("en_core_web_sm")
    return contradiction_model, embedder, summarizer, grammar_tool, nlp


contradiction_model, embedder, summarizer, grammar_tool, nlp = load_all_models()


# ─────────────────────────────────────────────────────────────────────────────
# TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_text(uploaded_file) -> str:
    """Extract plain text from a PDF or DOCX file."""
    text = ""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            raw = page.extract_text()
            if raw:
                text += raw + "\n"
    elif name.endswith(".docx"):
        doc = Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# SENTENCE SPLITTING
# ─────────────────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    """Use spaCy to split text into clean sentences."""
    doc = nlp(text)
    return [s.text.strip() for s in doc.sents if len(s.text.strip()) > 10]


# ─────────────────────────────────────────────────────────────────────────────
# DOCUMENT INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────

STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","is","are",
    "was","were","be","been","being","have","has","had","do","does","did","will",
    "would","shall","should","may","might","must","can","could","not","with","as",
    "by","from","that","this","it","its","he","she","they","we","you","i","my",
    "your","their","our","his","her","which","who","whom","what","when","where",
    "how","if","then","than","so","yet","both","either","neither","nor","just",
    "also","into","about","up","out","over","after","before","any","all","each",
    "more","most","other","some","such","no","only","same","even","much","well",
}

def compute_readability(text: str) -> float:
    """
    Flesch Reading Ease score (0–100, higher = easier).
    Formula: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
    """
    sentences = split_sentences(text)
    words = re.findall(r"\b[a-zA-Z']+\b", text)
    if not sentences or not words:
        return 0.0

    def count_syllables(word: str) -> int:
        word = word.lower().strip("'")
        vowels = re.findall(r"[aeiouy]+", word)
        count = len(vowels)
        if word.endswith("e") and count > 1:
            count -= 1
        return max(count, 1)

    total_syllables = sum(count_syllables(w) for w in words)
    asl = len(words) / len(sentences)
    asw = total_syllables / len(words)
    score = 206.835 - 1.015 * asl - 84.6 * asw
    return round(max(0, min(100, score)), 1)


def get_document_insights(text: str) -> dict:
    """Return a dict of useful document statistics."""
    sentences = split_sentences(text)
    words = re.findall(r"\b[a-zA-Z']+\b", text)
    word_count = len(words)
    # Most frequent meaningful words
    freq = Counter(w.lower() for w in words if w.lower() not in STOPWORDS and len(w) > 2)
    top_words = freq.most_common(12)
    readability = compute_readability(text)
    # Readability label
    if readability >= 70:
        read_label = "Easy"
    elif readability >= 50:
        read_label = "Moderate"
    else:
        read_label = "Complex"

    return {
        "word_count": word_count,
        "sentence_count": len(sentences),
        "avg_sentence_len": round(word_count / max(len(sentences), 1), 1),
        "unique_words": len(set(w.lower() for w in words)),
        "readability_score": readability,
        "readability_label": read_label,
        "top_words": top_words,
    }


# ─────────────────────────────────────────────────────────────────────────────
# KEYWORD EXTRACTION (TF-IDF)
# ─────────────────────────────────────────────────────────────────────────────

def extract_keywords(text: str, top_n: int = 20) -> list[tuple[str, float]]:
    """Extract top keywords using TF-IDF on sentence-level corpus."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=200,
        min_df=1,
    )
    try:
        tfidf = vectorizer.fit_transform(sentences)
    except ValueError:
        return []
    scores = tfidf.sum(axis=0).A1
    vocab = vectorizer.get_feature_names_out()
    ranked = sorted(zip(vocab, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# SMART SUMMARISATION
# ─────────────────────────────────────────────────────────────────────────────

def chunk_text(text: str, max_tokens: int = 900) -> list[str]:
    """Split text into chunks that fit within the model's token limit (~1024)."""
    sentences = split_sentences(text)
    chunks, current, current_len = [], [], 0
    for sent in sentences:
        sent_len = len(sent.split())
        if current_len + sent_len > max_tokens and current:
            chunks.append(" ".join(current))
            current, current_len = [sent], sent_len
        else:
            current.append(sent)
            current_len += sent_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def summarize_text(text: str) -> list[str]:
    """
    Summarise text using BART-large-CNN.
    Returns a list of bullet-point sentences.
    """
    chunks = chunk_text(text)
    bullet_points: list[str] = []
    for chunk in chunks:
        if len(chunk.split()) < 30:
            continue
        result = summarizer(
            chunk,
            max_length=130,
            min_length=30,
            do_sample=False,
        )
        summary_text = result[0]["summary_text"]
        # Split summary into individual sentences
        doc = nlp(summary_text)
        for sent in doc.sents:
            s = sent.text.strip()
            if s:
                bullet_points.append(s)
    return bullet_points


# ─────────────────────────────────────────────────────────────────────────────
# CONFLICT DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def check_conflicts(
    sentences1: list[str],
    sentences2: list[str],
    similarity_threshold: float = 0.45,
) -> list[tuple[str, str, float]]:
    """
    Detect contradictions between two sentence lists.
    Strategy:
      1. Compute cosine similarity between all sentence pairs.
      2. For pairs above threshold, run NLI classification.
      3. Return CONTRADICTION pairs with confidence score.
    """
    if not sentences1 or not sentences2:
        return []

    emb1 = embedder.encode(sentences1, convert_to_tensor=True, batch_size=32)
    emb2 = embedder.encode(sentences2, convert_to_tensor=True, batch_size=32)
    cosine_matrix = util.cos_sim(emb1, emb2)  # shape: (len1, len2)

    conflicts: list[tuple[str, str, float]] = []
    seen: set[tuple[int, int]] = set()

    for i, s1 in enumerate(sentences1):
        # Only consider top-3 most similar sentences to avoid O(n²) NLI calls
        top_j = torch.topk(cosine_matrix[i], k=min(3, len(sentences2))).indices.tolist()
        for j in top_j:
            score = cosine_matrix[i][j].item()
            if score < similarity_threshold or (i, j) in seen:
                continue
            seen.add((i, j))
            s2 = sentences2[j]
            result = contradiction_model(
                f"{s1} </s> {s2}",
                truncation=True,
                max_length=512,
            )
            label = result[0]["label"]
            confidence = result[0]["score"] * 100
            if label == "CONTRADICTION" and confidence > 60:
                conflicts.append((s1, s2, round(confidence, 1)))

    return conflicts


# ─────────────────────────────────────────────────────────────────────────────
# GRAMMAR & SPELL CHECKING
# ─────────────────────────────────────────────────────────────────────────────

def check_grammar(text: str) -> list[dict]:
    """
    Run LanguageTool on text.
    Returns list of dicts with error info and suggestions.
    """
    matches = grammar_tool.check(text)
    errors = []
    for m in matches:
        original = m.matchedText
        suggestions = m.replacements[:5]  # cap at 5 suggestions
        # Build auto-corrected version
        corrected = suggestions[0] if suggestions else original
        errors.append({
            "original": original,
            "context": m.context,
            "suggestions": suggestions,
            "corrected": corrected,
            "rule": m.ruleId,
            "message": m.message,
        })
    return errors


# ─────────────────────────────────────────────────────────────────────────────
# FLOWCHART GENERATION
# ─────────────────────────────────────────────────────────────────────────────

FLOW_PATTERNS = [
    # Explicit arrows
    r"[\u2192\->]+",
    # "Step N:" or "N." at sentence start
]

STEP_KEYWORDS = [
    "first", "second", "third", "fourth", "fifth",
    "next", "then", "after", "finally", "lastly",
    "step", "stage", "phase", "process",
    "begin", "start", "end", "complete", "finish",
]

def extract_flow_nodes(text: str) -> list[list[str]]:
    """
    Extract ordered sequences from text.
    Returns a list of chains (each chain is a list of node labels).
    """
    chains: list[list[str]] = []
    lines = text.split("\n")

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Pattern 1: "A → B → C" or "A -> B -> C"
        if re.search(r"[\u2192\->]+", line):
            parts = re.split(r"\s*[\u2192\->]+\s*", line)
            nodes = [p.strip() for p in parts if p.strip()]
            if len(nodes) >= 2:
                chains.append(nodes)
            continue
        # Pattern 2: Numbered/bulleted steps "1. Do X\n2. Do Y"
        if re.match(r"^\d+[\.\)]\s+", line):
            label = re.sub(r"^\d+[\.\)]\s+", "", line).strip()
            if chains and _last_chain_is_numbered(chains):
                chains[-1].append(label)
            else:
                chains.append([label])
            continue

    # Pattern 3: Sentences with sequential keywords
    sentences = split_sentences(text)
    sequential_sents = []
    for sent in sentences:
        low = sent.lower()
        if any(kw in low for kw in STEP_KEYWORDS):
            sequential_sents.append(_clean_node_label(sent))
    if len(sequential_sents) >= 2:
        chains.append(sequential_sents)

    return chains


def _last_chain_is_numbered(chains: list[list[str]]) -> bool:
    """Heuristic: if the last chain was built from numbered bullets."""
    return bool(chains)  # simple heuristic: extend last chain


def _clean_node_label(text: str, max_len: int = 48) -> str:
    """Trim and clean a node label for the flowchart."""
    label = re.sub(r"\s+", " ", text).strip()
    return label[:max_len] + "…" if len(label) > max_len else label


def build_flowchart(chains: list[list[str]]) -> graphviz.Digraph:
    """Render extracted node chains as a Graphviz flowchart."""
    dot = graphviz.Digraph(
        graph_attr={
            "bgcolor": "#0D0E1A",
            "rankdir": "TB",
            "splines": "curved",
            "pad": "0.4",
            "fontname": "DM Sans",
        },
        node_attr={
            "shape": "roundedbox",
            "style": "filled",
            "fillcolor": "#181A30",
            "color": "#6366F1",
            "fontcolor": "#E8E8F0",
            "fontname": "DM Sans",
            "fontsize": "12",
            "penwidth": "2",
        },
        edge_attr={
            "color": "#6366F1",
            "arrowhead": "vee",
            "arrowsize": "0.9",
            "fontcolor": "#9094B8",
            "fontname": "DM Sans",
            "fontsize": "10",
            "penwidth": "1.6",
        },
    )
    node_counter = [0]

    def make_id() -> str:
        node_counter[0] += 1
        return f"n{node_counter[0]}"

    colors = ["#6366F1", "#8B5CF6", "#EC4899", "#F472B6", "#38BDF8"]

    for chain_idx, chain in enumerate(chains):
        color = colors[chain_idx % len(colors)]
        prev_id = None
        for node_label in chain:
            nid = make_id()
            dot.node(nid, label=node_label, color=color)
            if prev_id:
                dot.edge(prev_id, nid)
            prev_id = nid

    return dot


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def render_insights(insights: dict):
    """Render the Document Insights Panel."""
    st.markdown(
        f"""
        <div class="insight-grid">
          <div class="insight-card">
            <div class="insight-val">{insights['word_count']:,}</div>
            <div class="insight-label">Words</div>
          </div>
          <div class="insight-card">
            <div class="insight-val">{insights['sentence_count']}</div>
            <div class="insight-label">Sentences</div>
          </div>
          <div class="insight-card">
            <div class="insight-val">{insights['avg_sentence_len']}</div>
            <div class="insight-label">Avg Sent. Length</div>
          </div>
          <div class="insight-card">
            <div class="insight-val">{insights['unique_words']:,}</div>
            <div class="insight-label">Unique Words</div>
          </div>
          <div class="insight-card">
            <div class="insight-val">{insights['readability_score']}</div>
            <div class="insight-label">Readability ({insights['readability_label']})</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Frequency bar chart (HTML)
    if insights["top_words"]:
        st.markdown('<div class="section-title">📊 Top Keywords by Frequency</div>', unsafe_allow_html=True)
        max_freq = insights["top_words"][0][1]
        bars_html = ""
        for word, freq in insights["top_words"]:
            pct = int((freq / max_freq) * 100)
            bars_html += f"""
            <div class="freq-bar-wrap">
              <div class="freq-label">{word} <span style="color:#6366F1;font-weight:600">{freq}</span></div>
              <div class="freq-bar-bg"><div class="freq-bar-fill" style="width:{pct}%"></div></div>
            </div>"""
        st.markdown(bars_html, unsafe_allow_html=True)


def render_keywords(keywords: list[tuple[str, float]]):
    """Render keyword cloud."""
    if not keywords:
        st.info("No keywords found.")
        return
    tags_html = '<div class="keyword-cloud">'
    for i, (kw, _) in enumerate(keywords):
        cls = "kw-tag kw-tag-hi" if i < 5 else "kw-tag"
        tags_html += f'<span class="{cls}">{kw}</span>'
    tags_html += "</div>"
    st.markdown(tags_html, unsafe_allow_html=True)


def render_summary(bullets: list[str]):
    """Render summary as styled bullet points."""
    if not bullets:
        st.warning("Could not generate a summary. The document may be too short.")
        return
    html = ""
    for b in bullets:
        html += f"""
        <div class="summary-bullet">
          <div class="bullet-dot"></div>
          <div class="bullet-text">{b}</div>
        </div>"""
    st.markdown(html, unsafe_allow_html=True)


def render_grammar_errors(errors: list[dict]):
    """Render grammar/spelling errors with suggestions."""
    if not errors:
        st.markdown('<div class="ai-success">✅ No spelling or grammar issues found!</div>', unsafe_allow_html=True)
        return
    st.markdown(
        f'<div class="ai-warn">⚠️ Found <strong>{len(errors)}</strong> spelling / grammar issues</div>',
        unsafe_allow_html=True,
    )
    for err in errors:
        suggestions_html = " ".join(
            f'<span class="suggestion-pill">{s}</span>' for s in err["suggestions"]
        ) or "<span style='color:#6B6F99;font-size:0.8rem'>No suggestions</span>"

        st.markdown(
            f"""
            <div class="err-card">
              <div class="err-original">✏️ <strong>Error:</strong> "{err['original']}"
                &nbsp;→&nbsp; {suggestions_html}
              </div>
              <div class="err-context">Context: …{err['context']}…</div>
              <div style="font-size:0.75rem;color:#6B6F99;margin-top:0.3rem">
                💡 {err['message']}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_conflicts(conflicts: list[tuple[str, str, float]], doc1_name: str, doc2_name: str):
    """Render detected conflicts as styled cards."""
    if not conflicts:
        st.markdown(
            '<div class="ai-success">✅ No contradictions detected between the documents.</div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        f'<div class="ai-warn">⚠️ <strong>{len(conflicts)}</strong> potential conflict(s) detected</div>',
        unsafe_allow_html=True,
    )
    for i, (s1, s2, conf) in enumerate(conflicts, start=1):
        st.markdown(
            f"""
            <div class="conflict-card">
              <div class="conflict-badge">CONFLICT #{i} &nbsp;·&nbsp; {conf}% confidence</div>
              <div class="sent-label sent-doc1">📘 {doc1_name}</div>
              <div class="sent-text" style="margin-bottom:0.8rem">{s1}</div>
              <div class="sent-label sent-doc2">📗 {doc2_name}</div>
              <div class="sent-text">{s2}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Hero Header ──────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-header">
          <div class="hero-title">🧠 AI Document Intelligence System</div>
          <div class="hero-sub">Contradiction Detection · Smart Summarisation · Flowchart Generator · Grammar Check</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── File Upload ───────────────────────────────────────────────────────────
    uploaded_files = st.file_uploader(
        "Upload one or two documents (PDF or DOCX)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Upload one document for analysis, or two documents to detect conflicts.",
    )

    if not uploaded_files:
        st.markdown(
            '<div class="ai-success" style="text-align:center;margin-top:2rem">'
            '📂 Upload one or two PDF / DOCX files to get started.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    if len(uploaded_files) > 2:
        st.warning("Please upload at most two documents.")
        return

    # ── Extract text ──────────────────────────────────────────────────────────
    with st.spinner("Extracting text…"):
        texts = [extract_text(f) for f in uploaded_files]

    for i, (f, t) in enumerate(zip(uploaded_files, texts)):
        if not t:
            st.error(f"Could not extract text from **{f.name}**. The file may be image-only or corrupted.")
            return

    # Pick primary document for single-doc features
    primary_text = texts[0]
    primary_name = uploaded_files[0].name

    # ── Display file info ─────────────────────────────────────────────────────
    cols = st.columns(len(uploaded_files))
    for col, f in zip(cols, uploaded_files):
        with col:
            st.markdown(
                f'<div class="doc-card">📄 <strong>{f.name}</strong>'
                f'<br><span style="color:#6B6F99;font-size:0.8rem">{f.size / 1024:.1f} KB</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_labels = ["📝 Spelling & Grammar", "📊 Summary & Insights", "🔑 Keywords", "🔁 Flowchart"]
    if len(uploaded_files) == 2:
        tab_labels.append("⚠️ Conflict Detection")

    tabs = st.tabs(tab_labels)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 1 — SPELLING & GRAMMAR
    # ═════════════════════════════════════════════════════════════════════════
    with tabs[0]:
        st.markdown('<div class="section-title">Spelling & Grammar Analysis</div>', unsafe_allow_html=True)

        if len(uploaded_files) == 1:
            targets = [(uploaded_files[0].name, texts[0])]
        else:
            targets = [(f.name, t) for f, t in zip(uploaded_files, texts)]

        for doc_name, doc_text in targets:
            with st.expander(f"📄 {doc_name}", expanded=True):
                if st.button(f"Check Grammar → {doc_name}", key=f"grammar_{doc_name}"):
                    with st.spinner("Analysing grammar & spelling…"):
                        errors = check_grammar(doc_text)
                    render_grammar_errors(errors)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 2 — SUMMARY & INSIGHTS
    # ═════════════════════════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown('<div class="section-title">Document Insights</div>', unsafe_allow_html=True)

        # Always show insights for doc 1; let user pick if 2 docs
        if len(uploaded_files) == 2:
            selected = st.radio(
                "Select document to analyse:",
                [f.name for f in uploaded_files],
                horizontal=True,
            )
            idx = [f.name for f in uploaded_files].index(selected)
            analysis_text = texts[idx]
        else:
            analysis_text = primary_text

        insights = get_document_insights(analysis_text)
        render_insights(insights)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🤖 Smart Summary</div>', unsafe_allow_html=True)

        if st.button("Generate Summary", key="summarise_btn"):
            with st.spinner("Summarising document — this may take a moment…"):
                bullets = summarize_text(analysis_text)
            render_summary(bullets)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 3 — KEYWORDS
    # ═════════════════════════════════════════════════════════════════════════
    with tabs[2]:
        st.markdown('<div class="section-title">🔑 Keyword & Important Phrase Extraction</div>', unsafe_allow_html=True)

        if len(uploaded_files) == 2:
            selected_kw = st.radio(
                "Select document:",
                [f.name for f in uploaded_files],
                horizontal=True,
                key="kw_radio",
            )
            idx_kw = [f.name for f in uploaded_files].index(selected_kw)
            kw_text = texts[idx_kw]
        else:
            kw_text = primary_text

        if st.button("Extract Keywords", key="kw_btn"):
            with st.spinner("Extracting keywords…"):
                keywords = extract_keywords(kw_text, top_n=25)
            render_keywords(keywords)

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 4 — FLOWCHART
    # ═════════════════════════════════════════════════════════════════════════
    with tabs[3]:
        st.markdown('<div class="section-title">🔁 Process Flowchart Generator</div>', unsafe_allow_html=True)
        st.caption(
            "Tip: Flowcharts work best with text containing arrows (→ or ->), "
            "numbered steps (1. 2. 3.), or sentences with keywords like "
            "*first, next, then, finally*."
        )

        # Let user also paste custom flow text
        flow_mode = st.radio(
            "Source:",
            ["Use uploaded document", "Enter custom text"],
            horizontal=True,
            key="flow_mode",
        )

        if flow_mode == "Enter custom text":
            custom_text = st.text_area(
                "Paste or type your process text:",
                placeholder='e.g. "Login → Verify OTP → Load Dashboard → Show Profile"',
                height=120,
            )
            flow_source = custom_text
        else:
            if len(uploaded_files) == 2:
                selected_flow = st.radio(
                    "Select document:",
                    [f.name for f in uploaded_files],
                    horizontal=True,
                    key="flow_doc_radio",
                )
                idx_fl = [f.name for f in uploaded_files].index(selected_flow)
                flow_source = texts[idx_fl]
            else:
                flow_source = primary_text

        if st.button("Generate Flowchart", key="flow_btn"):
            if not flow_source.strip():
                st.warning("Please provide some text first.")
            else:
                with st.spinner("Building flowchart…"):
                    chains = extract_flow_nodes(flow_source)

                if not chains:
                    st.markdown(
                        '<div class="ai-warn">⚠️ No clear process sequences detected. '
                        'Try entering text with arrows (→) or numbered steps.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    dot = build_flowchart(chains)
                    st.graphviz_chart(dot, use_container_width=True)
                    st.caption(f"Detected {len(chains)} sequence chain(s) with "
                               f"{sum(len(c) for c in chains)} total node(s).")

    # ═════════════════════════════════════════════════════════════════════════
    # TAB 5 — CONFLICT DETECTION (only for 2 docs)
    # ═════════════════════════════════════════════════════════════════════════
    if len(uploaded_files) == 2:
        with tabs[4]:
            st.markdown('<div class="section-title">⚠️ Conflict Detection</div>', unsafe_allow_html=True)
            st.caption(
                "The system uses semantic similarity + Natural Language Inference (BART-MNLI) "
                "to identify contradictions between the two documents."
            )

            threshold = st.slider(
                "Similarity threshold (lower = more candidates, slower)",
                min_value=0.3,
                max_value=0.8,
                value=0.45,
                step=0.05,
                help="Pairs above this cosine similarity are sent to NLI for contradiction check.",
            )

            if st.button("🔍 Detect Conflicts", key="conflict_btn"):
                with st.spinner("Computing embeddings & running NLI — please wait…"):
                    sents1 = split_sentences(texts[0])
                    sents2 = split_sentences(texts[1])
                    conflicts = check_conflicts(sents1, sents2, similarity_threshold=threshold)

                render_conflicts(conflicts, uploaded_files[0].name, uploaded_files[1].name)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
