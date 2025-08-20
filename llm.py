from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv(override=True)

@dataclass
class LLMConfig:
    provider: str = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    openai_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5")
    gemini_key: Optional[str] = os.getenv("GEMINI_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-pro")

SYSTEM_PROMPT = """You are an expert AI news analyst.
Task: Given a list of AI news items (title, source, url, date, optional summary),
Return a crisp briefing with:
- Top 3–5 headlines (each: 2–3 bullet points: what happened, why it matters, source w/ title)
- Notable new tools / model releases (bulleted)
- Regulation / business moves (bulleted)
- Research highlights (bulleted)
Constraints:
- Be concise. Prefer facts > hype. Avoid duplicate items.
- If rumors, say 'unconfirmed'.
- Use neutral tone.
"""

def _build_messages(items: List[Dict[str, Any]], extra_instructions: Optional[str] = None):
    user_content = {
        "objective": "Summarize & analyze AI news items into a concise brief.",
        "instructions": extra_instructions or "",
        "items": items[:30],  # keep context light but useful
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": str(user_content)},
    ]

@retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(3))
def summarize_with_openai(items: List[Dict[str, Any]], model: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    # Use the Responses API for best results; fallback to chat.completions if needed
    try:
        resp = client.responses.create(
            model=model,
            input=_build_messages(items)
        )
        # OpenAI Responses returns text in output_text
        return resp.output_text.strip()
    except Exception:
        # fallback for older clients
        cc = client.chat.completions.create(
            model=model,
            messages=_build_messages(items)
        )
        return cc.choices[0].message.content.strip()

@retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(3))
def summarize_with_gemini(items: List[Dict[str, Any]], model: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    sys = SYSTEM_PROMPT
    user = str({"items": items[:30]})
    model = genai.GenerativeModel(model_name=model, system_instruction=sys)
    resp = model.generate_content([user])
    return resp.text.strip()

def summarize_news(items: List[Dict[str, Any]], instructions: Optional[str] = None) -> str:
    cfg = LLMConfig()
    messages = _build_messages(items, instructions)
    if cfg.provider == "gemini" and cfg.gemini_key:
        return summarize_with_gemini(items, cfg.gemini_model)
    # default to OpenAI
    return summarize_with_openai(items, cfg.openai_model)
