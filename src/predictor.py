import re
from pathlib import Path

import kagglehub
import pandas as pd
from openai import OpenAI

from config import settings
from http_logs import HTTP_LOGS, NEGATIVE_CODES

client = OpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
    timeout=settings.request_timeout_s
)


data_dir = Path(kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"))
df = pd.read_csv(data_dir / "IMDB Dataset.csv")
df["review"] = df["review"].str.replace(r"<br\s*/?>", " ", regex=True).str.strip()

sample_df = pd.concat([
    df[df["sentiment"] == "positive"].sample(20, random_state=42),
    df[df["sentiment"] == "negative"].sample(20, random_state=42),
]).reset_index(drop=True)

POS = {"great", "good", "excellent", "amazing", "wonderful", "loved", "love", "best", "enjoyed", "brilliant"}
NEG = {"bad", "worst", "boring", "awful", "terrible", "waste", "horrible", "poor", "stupid", "dull"}

def rule_based(text: str) -> str:
    tokens = re.findall(r"[a-z']+", text.lower())
    pos = sum(t in POS for t in tokens)
    neg = sum(t in NEG for t in tokens)
    return "negative" if neg > pos else "positive"

def rule_based_log(line: str) -> str:
    match = re.search(r"\bstatus=(\d{3})\b", line)
    if match and match.group(1) in NEGATIVE_CODES:
        return "negative"
    return "positive"


def zero_shot(text: str) -> str:
    response = client.chat.completions.create(
        model = settings.llm_model_cheap,
        temperature=0,
        messages=[
            {"role": "system", "content": "Reply with one word only: positive or negative." },
            {"role": "user", "content": text[:1000]}
        ]
    )
    raw = (response.choices[0].message.content or "").strip().lower()
    return raw


y_true = [label for _, label in HTTP_LOGS]

rb_preds = [rule_based_log(t) for t, _ in HTTP_LOGS]
zs_preds = [zero_shot(t) for t, _ in HTTP_LOGS]

print(f"Rule-based accuracy: {sum(t == p for t, p in zip(y_true, rb_preds)) / len(y_true):.2%}")
print(f"LLM-based accuracy:  {sum(t == p for t, p in zip(y_true, zs_preds)) / len(y_true):.2%}")
