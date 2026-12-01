"""LangChain wrapper for the AI assistant page.

The app builds a prompt (ChatPromptTemplate), sends it through a chat model
(OpenAI or Google Gemini) and parses the text answer (StrOutputParser).
Interactions that the student evaluates are saved to report/ai_log.json so they
show up in the exported PDF report.
"""
import json
from datetime import datetime
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "report" / "ai_log.json"

PROVIDERS = {
    "OpenAI": {"default_model": "gpt-4o-mini", "key_name": "OPENAI_API_KEY"},
    "Google Gemini": {"default_model": "gemini-2.0-flash", "key_name": "GOOGLE_API_KEY"},
}

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a careful data science assistant helping a student with a project on English "
     "Premier League match statistics (3,800 matches, 2010/11 to 2019/20). Answer in plain "
     "language, be specific, and point out any risks or assumptions. Keep the answer under "
     "200 words."),
    ("human", "Project facts:\n{context}\n\nQuestion:\n{question}"),
])


def build_llm(provider, api_key, model_name):
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, api_key=api_key, temperature=0.2)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0.2)


def build_chain(llm):
    """prompt -> model -> plain text"""
    return PROMPT | llm | StrOutputParser()


def ask(chain, context, question):
    return chain.invoke({"context": context, "question": question})


# ------------------------------------------------------------------ saved log
def load_log():
    if LOG_PATH.exists():
        return json.loads(LOG_PATH.read_text())
    return []


def save_entry(entry):
    log = [e for e in load_log() if e["decision_id"] != entry["decision_id"]]
    entry["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    log.append(entry)
    log.sort(key=lambda e: e["decision_id"])
    LOG_PATH.parent.mkdir(exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, indent=2))
