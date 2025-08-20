# fx_ai_dashboard.py — Francis's AI Media + Labs Relevance Dashboard
# pip install: streamlit feedparser python-dateutil pytz requests

import time
import re
import datetime as dt
from urllib.parse import urlparse

import streamlit as st
import requests
import feedparser
from dateutil import parser as dtparser

st.set_page_config(page_title="Francis — AI Media + Labs", layout="wide")

st.title("📰 Francis's AI News — Labs + Media (Relevance Ranked)")
st.caption("Covers AI lab announcements + top tech media to capture releases & controversies like GPT-5 backlash.")

# ---------- Config ----------
DEFAULT_FEEDS = {
    # Labs & engineering
    "OpenAI Blog": "https://openai.com/blog/rss.xml",
    "Google AI Blog": "https://ai.googleblog.com/feeds/posts/default?alt=rss",
    "DeepMind": "https://deepmind.google/discover/blog/rss.xml",
    "Hugging Face Blog": "https://huggingface.co/blog/feed.xml",
    "Microsoft Research": "https://www.microsoft.com/en-us/research/feed/",
    "NVIDIA Developer Blog": "https://developer.nvidia.com/blog/feed/",

    # Tech media
    "MIT Technology Review — AI": "https://www.technologyreview.com/feed/tag/artificial-intelligence/",
    "TechCrunch — AI": "https://techcrunch.com/tag/artificial-intelligence/feed/",
    "The Verge — AI": "https://www.theverge.com/artificial-intelligence/rss/index.xml",
    "Ars Technica — AI": "https://feeds.arstechnica.com/arstechnica/technology-lab",
    "ZDNet — AI": "https://www.zdnet.com/topic/artificial-intelligence/rss.xml",
    "VentureBeat — AI": "https://venturebeat.com/category/ai/feed/",
    "AI News": "https://artificialintelligence-news.com/feed/",

    # Research
    "arXiv cs.AI": "https://export.arxiv.org/rss/cs.AI",
    "arXiv cs.CL": "https://export.arxiv.org/rss/cs.CL",
    "arXiv cs.LG": "https://export.arxiv.org/rss/cs.LG",
    "arXiv stat.ML": "https://export.arxiv.org/rss/stat.ML",
}

# Weights — higher means more likely to rank high in "Top Signals"
SOURCE_WEIGHTS = {
    # Labs
    "OpenAI Blog": 3.0,
    "Google AI Blog": 2.6,
    "DeepMind": 2.6,
    "Hugging Face Blog": 2.2,
    "Microsoft Research": 2.0,
    "NVIDIA Developer Blog": 2.0,
    # Media
    "The Verge — AI": 2.0,
    "Ars Technica — AI": 2.0,
    "VentureBeat — AI": 1.8,
    "MIT Technology Review — AI": 1.6,
    "TechCrunch — AI": 1.5,
    "ZDNet — AI": 1.5,
    "AI News": 1.4,
    # Research
    "arXiv cs.AI": 0.6,
    "arXiv cs.CL": 0.6,
    "arXiv cs.LG": 0.6,
    "arXiv stat.ML": 0.6,
}

# Keywords to boost relevance
KEYWORDS = [
    "gpt-5", "gpt5", "gpt-4", "gpt4", "gpt-5.1", "gpt-4.1",
    "gemini", "claude", "llama", "mixtral", "mistral",
    "qwen", "deepseek", "phi", "orca", "llm", "release", "launch",
    "general availability", "stable diffusion", "sora", "grok",
    "x.ai", "benchmark", "mmlu", "arena", "leaderboard"
]

TIMEZONE = "US/Eastern"
ITEMS_PER_SOURCE = 20
MAX_ITEMS = 80
CACHE_TTL_SECS = 1800

# ---------- Caching ----------
@st.cache_data(ttl=CACHE_TTL_SECS, show_spinner=False)
def fetch_text(url: str) -> str | None:
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "fx-ai-dashboard/1.2"})
        r.raise_for_status()
        return r.text
    except Exception:
        return None

# ---------- Utilities ----------
def parse_time(entry) -> dt.datetime | None:
    for key in ("published", "updated", "created"):
        val = getattr(entry, key, None)
        if val:
            try:
                return dtparser.parse(val)
            except:
                pass
    if getattr(entry, "published_parsed", None):
        try:
            return dt.datetime.fromtimestamp(time.mktime(entry.published_parsed), tz=dt.timezone.utc)
        except:
            pass
    return None

def domain(link: str) -> str:
    try:
        return urlparse(link).netloc.replace("www.", "")
    except:
        return ""

TAG_RE = re.compile(r"<.*?>", re.S)
SPACE_RE = re.compile(r"\s+")

def clean_text(s: str) -> str:
    if not s:
        return ""
    s = TAG_RE.sub("", s)
    s = SPACE_RE.sub(" ", s)
    return s.strip()

def score_item(src: str, title: str, summary: str, published: dt.datetime | None) -> float:
    score = SOURCE_WEIGHTS.get(src, 1.0)
    blob = f"{title} {summary}".lower()
    hits = sum(1 for kw in KEYWORDS if kw in blob)
    score += hits * 0.6
    if published:
        try:
            now = dt.datetime.now(dt.timezone.utc)
            if published.tzinfo is None:
                published = published.replace(tzinfo=dt.timezone.utc)
            hours = (now - published).total_seconds() / 3600.0
            if hours <= 72:
                score += max(0.0, 2.0 - (hours / 36.0))
        except:
            pass
    return score

def ingest(sources: dict[str, str]) -> list[dict]:
    rows = []
    seen = set()
    for name, url in sources.items():
        text = fetch_text(url)
        if not text:
            continue
        feed = feedparser.parse(text)
        for e in (feed.entries or [])[:ITEMS_PER_SOURCE]:
            title = (getattr(e, "title", "") or "(untitled)").strip()
            link = (getattr(e, "link", "") or "").strip()
            summary = clean_text(getattr(e, "summary", "") or getattr(e, "description", "") or "")
            pub = parse_time(e)
            key = f"{title.lower()}::{link.lower()}"
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "source": name,
                "title": title,
                "link": link,
                "summary": summary,
                "published": pub,
                "domain": domain(link),
            })
    for r in rows:
        r["score"] = score_item(r["source"], r["title"], r["summary"], r["published"])
    rows.sort(key=lambda r: (r["score"], r["published"] or dt.datetime.fromtimestamp(0)), reverse=True)
    return rows[:MAX_ITEMS]

def as_local_str(d: dt.datetime | None) -> str:
    if not d:
        return ""
    try:
        import pytz
        tz = pytz.timezone(TIMEZONE)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.astimezone(tz).strftime("%b %d, %Y • %I:%M %p %Z")
    except:
        return d.strftime("%b %d, %Y")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Controls")
    refresh = st.button("🔄 Refresh", use_container_width=True)
    labs_only = st.toggle("Labs only", value=False)
    last72 = st.toggle("Recent only (≤ 72 hours)", value=True)
    st.divider()
    st.write("Feeds:")
    for k in DEFAULT_FEEDS:
        st.write("•", k)

if refresh:
    fetch_text.clear()

# ---------- Fetch + filter ----------
rows = ingest(DEFAULT_FEEDS)

if labs_only:
    LABS = {
        "OpenAI Blog", "Google AI Blog", "DeepMind",
        "Hugging Face Blog", "Microsoft Research", "NVIDIA Developer Blog"
    }
    rows = [r for r in rows if r["source"] in LABS]

if last72:
    now_utc = dt.datetime.now(dt.timezone.utc)
    def is_recent(r):
        d = r["published"]
        if not d:
            return False
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return (now_utc - d).total_seconds() <= 72 * 3600
    rows = [r for r in rows if is_recent(r)]

# ---------- Top Signals ----------
st.subheader("🔥 Top Signals")
if not rows:
    st.warning("No items found. Try adjusting filters or click Refresh.")
else:
    for r in rows[:10]:
        when = as_local_str(r["published"])
        meta = " • ".join(bit for bit in [r["source"], when, r["domain"], f"score {r['score']:.1f}"] if bit)
        st.markdown(f"**[{r['title']}]({r['link']})**  \n"
                    f"<span style='color:#6b7280'>{meta}</span>", unsafe_allow_html=True)
        if r["summary"]:
            with st.expander("Summary", expanded=False):
                st.write(r["summary"])
        st.divider()

# ---------- Full Feed ----------
with st.expander("📚 Full ranked feed"):
    for r in rows:
        when = as_local_str(r["published"])
        meta = " • ".join(bit for bit in [r["source"], when, r["domain"], f"score {r['score']:.1f}"] if bit)
        st.markdown(f"- **[{r['title']}]({r['link']})** — *{meta}*")

st.caption(
    "Sources include AI labs (OpenAI, Google AI Blog, DeepMind, Hugging Face, Microsoft Research, NVIDIA Developer Blog), "
    "top tech media (The Verge, Ars Technica, VentureBeat, MIT Tech Review, TechCrunch, ZDNet, AI News), "
    "and research (arXiv cs.AI/cs.CL/cs.LG/stat.ML). "
    "Relevance = source weight + keyword hits + freshness boost."
)
