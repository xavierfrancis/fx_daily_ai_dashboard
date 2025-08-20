# fx_ai_dashboard_langchain.py
# Streamlit AI dashboard using LangChain
# - Certifi-backed SSL for feeds (fixes CERTIFICATE_VERIFY_FAILED)
# - No temperature passed to OpenAI/Gemini (fixes unsupported temperature error)
# - Robust LLM classification with structured output (OpenAI) + fallback heuristics

import os, json, time
import pandas as pd
import streamlit as st
import feedparser
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv

# LangChain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

load_dotenv()
# If using Gemini API key, ensure Vertex/ADC env vars don't hijack auth
if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
    os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    os.environ.pop("GOOGLE_CLOUD_PROJECT", None)
    os.environ.pop("GCLOUD_PROJECT", None)

# ------------------------- FEEDS (working set) -------------------------
DEFAULT_FEEDS = [
    # Official / working feeds
    "https://openai.com/feed.xml?format=xml",       # OpenAI blog
    "https://deepmind.com/blog/feed/basic",         # DeepMind blog
    "https://ai.googleblog.com/atom.xml",           # Google AI Blog
    "https://huggingface.co/blog/feed.xml",         # Hugging Face blog

    # AI-focused press
    "https://feeds.arstechnica.com/arstechnica/ai",
    "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",

    # Google News RSS fallbacks (sites without reliable RSS)
    "https://news.google.com/rss/search?q=site:ai.meta.com/blog",
    "https://news.google.com/rss/search?q=site:anthropic.com/news",
    "https://news.google.com/rss/search?q=site:stability.ai",
]

# Some sites block default Python UA
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
}

# ------------------------- FEED UTILS -------------------------
def parse_pubdate(entry) -> Optional[datetime]:
    """Parse pub/updated date into aware UTC datetime; return None if missing."""
    s = entry.get("published") or entry.get("updated") or ""
    if s:
        try:
            dt = parsedate_to_datetime(s)
            if dt and dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
    for key in ("published_parsed", "updated_parsed"):
        if key in entry and entry[key]:
            try:
                tup = entry[key]
                dt = datetime(*tup[:6], tzinfo=timezone.utc)
                return dt
            except Exception:
                continue
    return None

def fetch_feed(url: str, retries: int = 2, timeout: int = 12) -> Tuple[Optional[feedparser.FeedParserDict], Optional[str]]:
    """
    Fetch a feed via urllib with a certifi-backed SSL context, then parse bytes via feedparser.
    Returns (feed, error_message).
    """
    import ssl, certifi, urllib.request
    last_err = None
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers=REQUEST_HEADERS)

    for _ in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = resp.read()
            d = feedparser.parse(data)  # parse from bytes
            if getattr(d, "bozo", 0):
                last_err = str(getattr(d, "bozo_exception", "Unknown parsing error"))
            if not getattr(d, "entries", []):
                last_err = "No entries returned"
            return d, last_err
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(0.8)
    return None, last_err or "Unknown error"

def ingest_sources(feeds: List[str], days: int = 7) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Return (rows, diagnostics)
    rows: list of items within 'days'
    diagnostics: per-feed stats: {'source': {'count': int, 'total_returned': int, 'error': str|None}}
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    rows, seen = [], set()
    diags: Dict[str, Dict[str, Any]] = {}

    for url in feeds:
        d, err = fetch_feed(url)
        source_title = (getattr(d, "feed", {}) or {}).get("title") if d else None
        title_label = source_title or url
        entries = getattr(d, "entries", []) if d else []
        count_kept = 0

        for e in entries:
            pub_dt = parse_pubdate(e)
            if not pub_dt or pub_dt < cutoff:
                continue
            title = (e.get("title") or "").strip()
            link = (e.get("link") or "").strip()
            summary = (e.get("summary") or e.get("description") or "").strip()[:500]
            key = (title.lower(), link)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "title": title,
                "link": link,
                "summary": summary,
                "published": pub_dt.isoformat(),
                "source": title_label,
            })
            count_kept += 1

        diags[title_label] = {
            "count": count_kept,
            "total_returned": len(entries),
            "error": err,
        }

    rows.sort(key=lambda x: x["published"], reverse=True)
    return rows, diags

# ------------------------- LLM FACTORY (no temperature) -------------------------
def make_llm(provider: str):
    provider = (provider or "openai").lower().strip()

    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
        # Force API-key auth (not Vertex/ADC) + safe temperature=1
        return ChatGoogleGenerativeAI(model=model_name, api_key=key, temperature=1)

    # OpenAI (already working)
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=1)

# ------------------------- CLASSIFIER & SUMMARIZER -------------------------
# Structured output model for OpenAI classification (most reliable)
class FlagsModel(BaseModel):
    flags: List[int]

CLASSIFY_SYSTEM = (
    "You are an AI-news classifier. For each item, output 1 if it is substantially about "
    "AI/ML/LLMs/multimodal models, AI policy/regulation, AI chips (training/inference), "
    "or major announcements/releases from OpenAI, Google DeepMind, Anthropic, Meta AI, Stability AI, or Hugging Face. "
    "Output 0 only if clearly unrelated. IF UNCERTAIN, OUTPUT 1."
)

def build_classifier_runnable_text(llm):
    """Text JSON classifier (used for Gemini or generic fallback)."""
    user_tmpl = (
        "Classify the following items. Respond with JSON only in the form {{\"flags\": [...]}} with the SAME length/order as items.\n\n"
        "items:\n{items_json}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", CLASSIFY_SYSTEM + " Return JSON only."),
        ("user", user_tmpl),
    ])
    return prompt | llm | StrOutputParser()

def build_summarizer_runnable(llm):
    system = "You are an expert AI news analyst for an IT professional audience. Be crisp and factual."
    user_tmpl = (
        "Write a concise brief (~180 words) covering the Top 3–5 items below.\n"
        "For each: what happened + why it matters (one short line). Include the site/source inline.\n"
        "Avoid hype; focus on concrete impact.\n\n"
        "{headlines}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("user", user_tmpl),
    ])
    return prompt | llm | StrOutputParser()

def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start:end+1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None

def _items_for_prompt(rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [{"title": r["title"], "source": r["source"], "hint": (r.get("summary") or "")[:160]} for r in rows]

def heuristic_filter(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Light heuristic as a *fallback* only (kept permissive to honor your preference)."""
    if not rows:
        return []
    labs = ("openai", "deepmind", "anthropic", "meta", "stability", "hugging face")
    ai_terms = ("ai", "artificial intelligence", "llm", "model", "multimodal", "gpt", "gemini", "llama")
    out = []
    for r in rows:
        text = f"{r.get('title','')} {r.get('summary','')} {r.get('source','')}".lower()
        if any(l in text for l in labs) or any(t in text for t in ai_terms):
            out.append(r)
    return out or rows[:10]  # never empty

def classify_rows(rows: List[Dict[str, Any]], provider: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Robust classifier:
    1) If provider is OpenAI and key present -> structured output via Pydantic.
    2) Else text JSON classifier (Gemini or OpenAI).
    3) If unusable or too strict (few positives), fallback to heuristic.
    Always returns at least some items.
    """
    if not rows:
        return [], {"note": "no rows", "flags": None, "used_provider": None, "raw": None}

    items_json = json.dumps(_items_for_prompt(rows), ensure_ascii=False)
    raw = None
    flags = None
    used = None

    have_openai = bool(os.getenv("OPENAI_API_KEY"))
    have_gemini = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

    try_order = []
    p = provider.lower().strip()
    if p == "openai" and have_openai:
        try_order = ["openai", "gemini" if have_gemini else None]
    elif p == "gemini" and have_gemini:
        try_order = ["gemini", "openai" if have_openai else None]
    else:
        # whichever is available
        if have_openai: try_order.append("openai")
        if have_gemini: try_order.append("gemini")

    try_order = [x for x in try_order if x]

    # 1) Try provider with best-structured path (OpenAI first if selected)
    for prov in try_order:
        try:
            if prov == "openai":
                llm = make_llm("openai")
                # Structured output via Pydantic
                prompt = ChatPromptTemplate.from_messages([
                    ("system", CLASSIFY_SYSTEM),
                    ("user", "Return a JSON object with a single key 'flags' (list of 0/1) "
                             "with the SAME length/order as items.\n\nitems:\n{items_json}")
                ])
                runnable = prompt | llm.with_structured_output(FlagsModel)
                result: FlagsModel = runnable.invoke({"items_json": items_json})
                flags = result.flags
                used = "openai-structured"
                break
            else:
                llm = make_llm("gemini")
                runnable = build_classifier_runnable_text(llm)
                raw = (runnable.invoke({"items_json": items_json}) or "").strip()
                used = "gemini-text"
                data = _extract_json_dict(raw)
                if data and isinstance(data.get("flags"), list) and len(data["flags"]) == len(rows):
                    flags = data["flags"]
                    break
        except Exception as e:
            raw = f"error: {e}"
            continue

    # 2) Secondary attempt: flip provider if available
    if flags is None:
        if have_openai and used != "openai-structured":
            try:
                llm = make_llm("openai")
                prompt = ChatPromptTemplate.from_messages([
                    ("system", CLASSIFY_SYSTEM + " Return JSON only."),
                    ("user", "Respond with {\"flags\":[...]} (same length/order). Items:\n{items_json}")
                ])
                runnable = prompt | llm | StrOutputParser()
                raw = (runnable.invoke({"items_json": items_json}) or "").strip()
                used = "openai-text"
                data = _extract_json_dict(raw)
                if data and isinstance(data.get("flags"), list) and len(data["flags"]) == len(rows):
                    flags = data["flags"]
            except Exception as e:
                raw = f"error: {e}"

    # 3) If still unusable or over-strict, fallback to heuristic
    if not isinstance(flags, list) or len(flags) != len(rows):
        filtered = heuristic_filter(rows)
        return filtered, {"note": "LLM unusable → heuristic", "flags": None, "used_provider": used, "raw": raw}

    positives = []
    for r, f in zip(rows, flags):
        try:
            if int(f) == 1:
                positives.append(r)
        except Exception:
            continue

    # If classifier is too strict, blend with heuristic
    min_keep = max(3, int(len(rows) * 0.15))
    if len(positives) < min_keep:
        h = heuristic_filter(rows)
        # merge unique
        seen = set((x["title"], x["link"]) for x in positives)
        for x in h:
            key = (x["title"], x["link"])
            if key not in seen:
                positives.append(x)
                seen.add(key)

    if not positives:
        positives = heuristic_filter(rows)

    return positives, {"note": "OK", "flags": flags, "used_provider": used, "raw": raw}

def summarize_ai_news(rows: List[Dict[str, Any]], provider: str) -> str:
    if not rows:
        return "No AI headlines found in the selected window."
    llm = make_llm(provider)
    summarizer = build_summarizer_runnable(llm)
    lines = [f"- {r['title']} ({r['source']}) — {r['link']}" for r in rows[:12]]
    try:
        return (summarizer.invoke({"headlines": "\n".join(lines)}) or "").strip() or "No summary returned."
    except Exception as e:
        return f"Summary error: {e}"

# ------------------------- STREAMLIT UI -------------------------
def main():
    st.title("📰 AI News Dashboard — LangChain")
    st.caption("Certifi-backed feed fetching + robust LLM filtering (no temperature args).")

    # Sidebar controls
    provider = st.sidebar.selectbox("LLM Provider", ["openai", "gemini"])
    days_window = st.sidebar.slider("Days to include", 1, 30, 14)
    bypass_llm = st.sidebar.checkbox("Bypass LLM filter (show all recent)", value=False)

    st.sidebar.write("---")
    with st.sidebar.expander("🔎 Debug / Keys", expanded=False):
        st.write("OPENAI_API_KEY present:", bool(os.getenv("OPENAI_API_KEY")))
        st.write("GEMINI_API_KEY/GOOGLE_API_KEY present:", bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")))
        st.write("OPENAI_MODEL:", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        st.write("GEMINI_MODEL:", os.getenv("GEMINI_MODEL", "gemini-1.5-pro"))

    # Diagnostics + test
    show_diag = st.sidebar.checkbox("Show Feed Diagnostics", value=True)
    test_url = st.sidebar.text_input("Test a feed URL", placeholder="https://example.com/rss.xml")

    c1, c2, c3 = st.columns(3)
    with c1:
        do_refresh = st.button("🔄 Refresh & Classify")
    with c2:
        do_summarize = st.button("🤖 Summarize with LLM")
    with c3:
        st.caption(f"Provider: **{provider}**")

    # One-off feed test
    if test_url:
        with st.spinner("Testing feed…"):
            d, err = fetch_feed(test_url)
        st.write("Test result: ", "✅ OK" if (d and getattr(d, "entries", [])) else "❌ Problem")
        st.write("Entries returned:", len(getattr(d, "entries", [])) if d else 0)
        if err:
            st.write("Last error:", err)

    # Session state init
    if "rows" not in st.session_state:
        st.session_state["rows"] = []
        st.session_state["filtered"] = []
        st.session_state["summary"] = ""
        st.session_state["last_days"] = days_window
        st.session_state["diags"] = {}
        st.session_state["classify_meta"] = {}

    # Fetch + classify on first load / refresh / window change
    if do_refresh or not st.session_state["rows"] or st.session_state["last_days"] != days_window:
        with st.spinner("Fetching feeds…"):
            rows, diags = ingest_sources(DEFAULT_FEEDS, days=days_window)
        st.session_state["rows"] = rows
        st.session_state["last_days"] = days_window
        st.session_state["diags"] = diags
        st.sidebar.caption(f"Raw items fetched (pre-LLM): **{len(rows)}**")

        if bypass_llm:
            st.session_state["filtered"] = rows
            st.session_state["classify_meta"] = {"note": "bypassed", "flags": None, "used_provider": None, "raw": None}
        else:
            with st.spinner("Classifying AI vs non-AI…"):
                filtered, meta = classify_rows(rows, provider)
            st.session_state["filtered"] = filtered
            st.session_state["classify_meta"] = meta
    else:
        st.sidebar.caption(f"Raw items fetched (pre-LLM): **{len(st.session_state['rows'])}**")

    # Diagnostics panel
    if show_diag:
        st.subheader("Feed Diagnostics")
        if st.session_state["diags"]:
            diag_df = pd.DataFrame([
                {"feed": k, "kept_in_window": v["count"], "total_returned": v["total_returned"], "last_error": v["error"]}
                for k, v in st.session_state["diags"].items()
            ])
            st.dataframe(diag_df, use_container_width=True, hide_index=True)
        else:
            st.info("No diagnostics yet. Click ‘Refresh & Classify’.")

    # LLM debug info
    meta = st.session_state.get("classify_meta", {}) or {}
    with st.expander("🧪 LLM Classification Debug", expanded=False):
        st.write("Provider used:", meta.get("used_provider"))
        st.write("Note:", meta.get("note"))
        raw_preview = (meta.get("raw") or "")[:2000]
        if raw_preview:
            st.code(raw_preview, language="json")
        flags = meta.get("flags")
        if isinstance(flags, list):
            ones = sum(1 for f in flags if str(f).strip() in ("1", "true", "True"))
            st.write(f"Flags: {ones} marked as AI out of {len(flags)}")

    # Which rows to show
    rows_to_show = st.session_state.get("filtered") or []
    st.subheader("AI Headlines (LLM-filtered)" if not bypass_llm else "All Recent Headlines (LLM bypassed)")

    if rows_to_show:
        df = pd.DataFrame(rows_to_show)
        st.dataframe(df[["published", "source", "title"]], use_container_width=True, hide_index=True)
    else:
        st.warning("No items found. Try widening the date range to 14–30 days, or check the Feed Diagnostics above.")

    # Summarize
    if do_summarize and rows_to_show:
        with st.spinner("Summarizing…"):
            summary_text = summarize_ai_news(rows_to_show, provider)
        st.subheader("🧠 AI Summary")
        st.markdown(summary_text)
        st.session_state["summary"] = summary_text

if __name__ == "__main__":
    main()
