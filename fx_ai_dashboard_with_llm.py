# fx_ai_dashboard.py
import os
import re
import feedparser
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv

load_dotenv()

# ---- Optional client imports (handle absence gracefully) ----
_OPENAI_OK = False
_GEMINI_OK = False
try:
    from openai import OpenAI as _OpenAI
    _OPENAI_OK = True
except Exception:
    pass

try:
    import google.generativeai as genai
    _GEMINI_OK = True
except Exception:
    pass

# ------------------ Feeds ------------------
DEFAULT_FEEDS = [
    # Labs (official)
    "https://openai.com/blog/rss.xml",
    "https://deepmind.google/discover/rss.xml",
    "https://www.anthropic.com/news/rss.xml",
    "https://ai.meta.com/blog/rss/",
    "https://stability.ai/blog.rss",
    "https://huggingface.co/blog/feed.xml",
    # AI-focused press
    "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    "https://feeds.arstechnica.com/arstechnica/ai",
    "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml",
]

# ------------- AI-only keyword filter -------------
AI_KEYWORDS = re.compile(
    r"\b("
    r"ai|artificial intelligence|machine learning|ml|deep learning|dl|"
    r"llm|large language model|multimodal|vector search|embedding|"
    r"transformer|diffusion|genai|agentic|autonomous agent|"
    r"gpt|gpt\-5|gpt\-4|o3|o1|"
    r"claude|anthropic|"
    r"gemini|deepmind|"
    r"llama|llama\-3|llama\-4|meta ai|"
    r"stability ai|stable diffusion|"
    r"hugging face|huggingface|"
    r"openweight|open weights|fine\-tune|finetune|rlaif|rlhf|sft|"
    r"world model|genie"
    r")\b",
    re.IGNORECASE,
)
NEGATIVE_HINTS = re.compile(
    r"\b(sports?|football|baseball|basketball|soccer|olympic|celebrity|gossip|recipe|travel)\b",
    re.IGNORECASE,
)

# ------------------ Helpers ------------------
def parse_pubdate(entry) -> datetime | None:
    s = entry.get("published") or entry.get("updated") or ""
    if not s and "published_parsed" in entry and entry.published_parsed:
        try:
            return datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        except Exception:
            return None
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
        if dt and dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None

def is_ai_story(title: str, summary: str, source: str) -> bool:
    blob = f"{title}\n{summary}\n{source}"
    if NEGATIVE_HINTS.search(blob):
        return False
    return bool(AI_KEYWORDS.search(blob))

def ingest_sources(feeds, days=7, ai_only=True):
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    rows = []
    for url in feeds:
        d = feedparser.parse(url)
        source_title = (getattr(d, "feed", {}) or {}).get("title") or url
        for e in d.entries:
            pub_dt = parse_pubdate(e)
            if not pub_dt or pub_dt < cutoff:
                continue
            title = (e.get("title") or "").strip()
            link = (e.get("link") or "").strip()
            summary = (e.get("summary") or e.get("description") or "").strip()
            if ai_only and not is_ai_story(title, summary, source_title):
                continue
            rows.append({
                "title": title,
                "link": link,
                "summary": summary,
                "published": pub_dt.isoformat(),
                "source": source_title,
            })
    # de-dup and sort
    seen, deduped = set(), []
    for r in rows:
        key = (r["title"].lower(), r["link"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    deduped.sort(key=lambda x: x["published"], reverse=True)
    return deduped

# ------------------ LLM summarizers ------------------
def summarize_with_openai(prompt: str) -> str:
    """Try Chat Completions first (broadly compatible), then Responses API.
       Avoid unsupported params (no temperature, no max_tokens)."""
    if not _OPENAI_OK:
        return "⚠️ OpenAI client not installed."
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ OPENAI_API_KEY not set in .env."
    client = _OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-5")  # set 'gpt-5' if you have access

    # 1) Chat Completions (generally tolerant)
    try:
        cc = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You summarize AI news crisply for IT pros."},
                {"role": "user", "content": prompt},
            ],
            # no temperature, no max_tokens to avoid new-model errors
        )
        text = cc.choices[0].message.content if cc and cc.choices else ""
        if text and text.strip():
            return text.strip()
    except Exception as e:
        # Keep going; try Responses API next
        last_err = f"(chat.completions) {e}"

    # 2) Responses API
    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": "You summarize AI news crisply for IT pros."},
                {"role": "user", "content": prompt},
            ],
            # Use only supported parameter names for new models:
            max_output_tokens=350,
        )
        # Prefer output_text (SDK helper), fall back to walking the content
        if hasattr(resp, "output_text") and resp.output_text:
            return resp.output_text.strip()
        # Fallback crawl
        if getattr(resp, "output", None):
            parts = []
            for ch in resp.output:
                for c in getattr(ch, "content", []) or []:
                    if c.get("type") == "output_text":
                        parts.append(c.get("text") or "")
            text = "\n".join([p for p in parts if p]).strip()
            if text:
                return text
        return "⚠️ OpenAI returned no text."
    except Exception as e:
        return f"OpenAI error: {e}"

def summarize_with_gemini(prompt: str) -> str:
    if not _GEMINI_OK:
        return "⚠️ Gemini client not installed."
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return "⚠️ GEMINI_API_KEY (or GOOGLE_API_KEY) not set."
    try:
        genai.configure(api_key=key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
        model = genai.GenerativeModel(model_name)
        resp = model.generate_content(prompt)
        if resp and getattr(resp, "text", None):
            return resp.text.strip()
        # Fallback: collect candidates text if available
        if resp and getattr(resp, "candidates", None):
            for c in resp.candidates:
                if c and getattr(c, "content", None):
                    parts = [p.text for p in c.content.parts if getattr(p, "text", None)]
                    if parts:
                        return "\n".join(parts).strip()
        return "⚠️ Gemini returned no text."
    except Exception as e:
        return f"Gemini error: {e}"

def summarize_news(rows, provider="openai") -> str:
    lines = [f"- {r['title']} ({r['source']}) — {r['link']}" for r in rows[:12]]
    if not lines:
        return "No AI headlines found in the selected window."
    prompt = (
        "You are an expert AI news analyst. Write a concise brief (~180 words) with:\n"
        "• Top 3–5 headlines (what happened + why it matters)\n"
        "• Include source/site in the headline line\n"
        "Avoid hype; focus on concrete facts and impact.\n\nHeadlines:\n" + "\n".join(lines)
    )
    provider = provider.lower().strip()
    if provider == "gemini":
        return summarize_with_gemini(prompt)
    # default: openai
    return summarize_with_openai(prompt)

# ------------------ Streamlit UI ------------------
def main():
    st.title("📰 AI News Dashboard (AI-only)")
    st.caption("Shows only AI/ML/LLM items from the last N days.")

    provider = st.sidebar.selectbox("LLM Provider", ["openai", "gemini"])
    days_window = st.sidebar.slider("Days to include", 1, 14, 7)

    # Debug panel
    with st.sidebar.expander("🔎 Debug", expanded=False):
        st.write("OpenAI lib:", "installed ✅" if _OPENAI_OK else "missing ❌")
        st.write("Gemini lib:", "installed ✅" if _GEMINI_OK else "missing ❌")
        st.write("OPENAI_API_KEY present:", bool(os.getenv("OPENAI_API_KEY")))
        st.write("GEMINI_API_KEY/GOOGLE_API_KEY present:", bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")))
        st.write("OPENAI_MODEL:", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        st.write("GEMINI_MODEL:", os.getenv("GEMINI_MODEL", "gemini-2.0-pro"))

    col1, col2 = st.columns(2)
    with col1:
        do_refresh = st.button("🔄 Refresh Feeds")
    with col2:
        do_summarize = st.button("🤖 Summarize with LLM")

    # Ensure session state
    if "rows" not in st.session_state:
        st.session_state["rows"] = []
        st.session_state["last_days"] = days_window

    # Fetch on first load, refresh, or days change
    if do_refresh or not st.session_state["rows"] or st.session_state["last_days"] != days_window:
        st.session_state["rows"] = ingest_sources(DEFAULT_FEEDS, days=days_window, ai_only=True)
        st.session_state["last_days"] = days_window

    rows = st.session_state["rows"]

    st.subheader("Latest AI Headlines")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df[["published", "source", "title"]], use_container_width=True, hide_index=True)
    else:
        st.info("No AI items found in this window. Try widening the range to 10–14 days.")

    if do_summarize and rows:
        with st.spinner("Summarizing…"):
            brief = summarize_news(rows, provider=provider)
        st.subheader("🧠 AI Summary")
        if brief.strip().startswith(("OpenAI error:", "Gemini error:", "⚠️")):
            st.error(brief)
        else:
            st.markdown(brief)
        st.session_state["brief"] = brief

if __name__ == "__main__":
    main()
