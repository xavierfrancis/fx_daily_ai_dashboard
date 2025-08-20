# fx_ai_dashboard.py — LLM-only filtering (no keyword lists)
import os, json, feedparser, pandas as pd, streamlit as st
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv

load_dotenv()

# Optional clients (handle absence gracefully)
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

def parse_pubdate(entry):
    s = entry.get("published") or entry.get("updated") or ""
    if not s and "published_parsed" in entry and entry.published_parsed:
        try: return datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        except Exception: return None
    if not s: return None
    try:
        dt = parsedate_to_datetime(s)
        if dt and dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None

def ingest_sources(feeds, days=7):
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    rows, seen = [], set()
    for url in feeds:
        d = feedparser.parse(url)
        source_title = (getattr(d, "feed", {}) or {}).get("title") or url
        for e in d.entries:
            pub_dt = parse_pubdate(e)
            if not pub_dt or pub_dt < cutoff: 
                continue
            title = (e.get("title") or "").strip()
            link = (e.get("link") or "").strip()
            summary = (e.get("summary") or e.get("description") or "").strip()[:400]
            key = (title.lower(), link)
            if key in seen: 
                continue
            seen.add(key)
            rows.append({
                "title": title,
                "link": link,
                "summary": summary,
                "published": pub_dt.isoformat(),
                "source": source_title,
            })
    rows.sort(key=lambda x: x["published"], reverse=True)
    return rows

# ---------- LLM classifier (no keywords) ----------
CLASSIFY_SYSTEM = (
    "You are a strict news classifier. "
    "For each item, return 1 if it is about AI/ML/LLMs/multimodal models, "
    "AI policy/regulation, AI chips for training/inference, AI product or model releases, "
    "or AI research; otherwise return 0. "
    "Output ONLY a JSON array of 0/1 flags, one per item, in the same order."
)

def _build_items_for_prompt(rows):
    return [{"title": r["title"], "source": r["source"], "hint": r["summary"][:120]} for r in rows]

def _classify_with_openai(items):
    if not _OPENAI_OK or not os.getenv("OPENAI_API_KEY"): 
        return None
    client = _OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # set 'gpt-5' if you have it
    user_msg = "Classify the following items. Respond with a JSON array only.\nitems:\n" + json.dumps(items, ensure_ascii=False)

    # Chat Completions first
    try:
        cc = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": CLASSIFY_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )
        return json.loads((cc.choices[0].message.content or "").strip())
    except Exception:
        pass

    # Responses API fallback
    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": CLASSIFY_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            max_output_tokens=200,
        )
        text = getattr(resp, "output_text", "") or ""
        if not text and getattr(resp, "output", None):
            parts = []
            for ch in resp.output:
                for c in getattr(ch, "content", []) or []:
                    if c.get("type") == "output_text":
                        parts.append(c.get("text") or "")
            text = "\n".join(parts)
        text = (text or "").strip()
        return json.loads(text) if text else None
    except Exception:
        return None

def _classify_with_gemini(items):
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not _GEMINI_OK or not key: 
        return None
    try:
        genai.configure(api_key=key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
        model = genai.GenerativeModel(model_name)
        prompt = CLASSIFY_SYSTEM + "\n\nClassify the following items. Respond with a JSON array only.\nitems:\n" + json.dumps(items, ensure_ascii=False)
        resp = model.generate_content(prompt)
        text = (getattr(resp, "text", "") or "").strip()
        if not text and getattr(resp, "candidates", None):
            for c in resp.candidates:
                if c and getattr(c, "content", None):
                    parts = [p.text for p in c.content.parts if getattr(p, "text", None)]
                    if parts:
                        text = "\n".join(parts).strip()
                        break
        return json.loads(text) if text else None
    except Exception:
        return None

@st.cache_data(ttl=600, show_spinner=False)
def llm_filter_rows(rows, provider: str):
    if not rows: 
        return []
    items = _build_items_for_prompt(rows)
    flags = None
    if provider.lower() == "gemini":
        flags = _classify_with_gemini(items) or _classify_with_openai(items)
    else:
        flags = _classify_with_openai(items) or _classify_with_gemini(items)
    if not isinstance(flags, list) or len(flags) != len(rows):
        # If classification fails, return originals so UI still works
        return rows
    keep = [r for r, f in zip(rows, flags) if str(f).strip() in ("1", "true", "True")]
    return keep

# ---------- Summarizer ----------
def summarize_with_openai(prompt: str) -> str:
    if not _OPENAI_OK or not os.getenv("OPENAI_API_KEY"):
        return "⚠️ OpenAI not configured."
    client = _OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    # Chat Completions first
    try:
        cc = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You summarize AI news crisply for IT pros."},
                {"role": "user", "content": prompt},
            ],
        )
        txt = (cc.choices[0].message.content or "").strip()
        if txt: return txt
    except Exception:
        pass
    # Responses API fallback
    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": "You summarize AI news crisply for IT pros."},
                {"role": "user", "content": prompt},
            ],
            max_output_tokens=350,
        )
        out = getattr(resp, "output_text", "") or ""
        if not out and getattr(resp, "output", None):
            parts = []
            for ch in resp.output:
                for c in getattr(ch, "content", []) or []:
                    if c.get("type") == "output_text":
                        parts.append(c.get("text") or "")
            out = "\n".join(parts)
        return out.strip() or "⚠️ OpenAI returned no text."
    except Exception as e:
        return f"OpenAI error: {e}"

def summarize_with_gemini(prompt: str) -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not _GEMINI_OK or not key:
        return "⚠️ Gemini not configured."
    try:
        genai.configure(api_key=key)
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-1.5-pro"))
        resp = model.generate_content(prompt)
        txt = (getattr(resp, "text", "") or "").strip()
        if not txt and getattr(resp, "candidates", None):
            for c in resp.candidates:
                if c and getattr(c, "content", None):
                    parts = [p.text for p in c.content.parts if getattr(p, "text", None)]
                    if parts:
                        txt = "\n".join(parts).strip()
                        break
        return txt or "⚠️ Gemini returned no text."
    except Exception as e:
        return f"Gemini error: {e}"

def summarize_news(rows, provider="openai") -> str:
    lines = [f"- {r['title']} ({r['source']}) — {r['link']}" for r in rows[:12]]
    if not lines:
        return "No AI headlines found in the selected window."
    prompt = (
        "You are an expert AI news analyst. Write a concise brief (~180 words) with:\n"
        "• Top 3–5 headlines (what happened + why it matters)\n"
        "• Include the source/site in each line\n"
        "Avoid hype; focus on concrete facts and impact.\n\nHeadlines:\n" + "\n".join(lines)
    )
    return summarize_with_gemini(prompt) if provider.lower()=="gemini" else summarize_with_openai(prompt)

# ---------- UI ----------
def main():
    st.title("📰 AI News Dashboard — LLM-filtered (no keywords)")
    st.caption("LLM classifies AI news (last N days). No hardcoded keyword lists.")

    provider = st.sidebar.selectbox("LLM Provider", ["openai", "gemini"])
    days_window = st.sidebar.slider("Days to include", 1, 14, 7)
    st.sidebar.write("---")
    with st.sidebar.expander("🔎 Debug", expanded=False):
        st.write("OpenAI client:", "✅" if _OPENAI_OK else "❌")
        st.write("Gemini client:", "✅" if _GEMINI_OK else "❌")
        st.write("OPENAI_API_KEY present:", bool(os.getenv("OPENAI_API_KEY")))
        st.write("GEMINI_API_KEY/GOOGLE_API_KEY present:", bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")))
        st.write("OPENAI_MODEL:", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        st.write("GEMINI_MODEL:", os.getenv("GEMINI_MODEL", "gemini-1.5-pro"))

    c1, c2 = st.columns(2)
    with c1: do_refresh = st.button("🔄 Refresh Feeds")
    with c2: do_summarize = st.button("🤖 Summarize with LLM")

    if "rows" not in st.session_state:
        st.session_state["rows"] = []
        st.session_state["filtered"] = []
        st.session_state["last_days"] = days_window

    if do_refresh or not st.session_state["rows"] or st.session_state["last_days"] != days_window:
        st.session_state["rows"] = ingest_sources(DEFAULT_FEEDS, days=days_window)
        st.session_state["last_days"] = days_window
        with st.spinner("Classifying AI vs non-AI with LLM…"):
            st.session_state["filtered"] = llm_filter_rows(st.session_state["rows"], provider)

    rows = st.session_state["filtered"] or []

    st.subheader("AI Headlines (LLM-filtered)")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df[["published", "source", "title"]], use_container_width=True, hide_index=True)
    else:
        st.info("No AI items found. Try widening the date range or check API keys.")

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

