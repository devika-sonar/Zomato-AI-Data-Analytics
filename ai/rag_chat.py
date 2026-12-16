import math
import os
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import snowflake.connector
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

CHAT_MODEL = "openai/gpt-oss-120b"
NEW_REVIEWS = 500
TOP_K = 5
CACHE_FILE = str(Path(__file__).with_name("review_reviews_cache.parquet"))

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "i", "my", "we", "they", "this",
}


def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return [t for t in tokens if t not in STOP_WORDS]


def read_reviews_from_snowflake():
    conn = snowflake.connector.connect(
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        user=os.getenv("SNOWFLAKE_USER"),
        password=os.getenv("SNOWFLAKE_PASSWORD"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database=os.getenv("SNOWFLAKE_DATABASE"),
        schema=os.getenv("SNOWFLAKE_SCHEMA"),
    )

    query = f"""
        SELECT REVIEW_ID, CITY, RATING, COMMENT
        FROM ZOMATO.STAGING.STG_REVIEWS
        SAMPLE ({NEW_REVIEWS} ROWS)
    """
    df = conn.cursor().execute(query).fetch_pandas_all()
    conn.close()

    df.columns = [col.lower() for col in df.columns]
    return df


@st.cache_data()
def load_reviews():
    if os.path.exists(CACHE_FILE):
        return pd.read_parquet(CACHE_FILE)

    df = read_reviews_from_snowflake()
    df.to_parquet(CACHE_FILE)
    return df


def find_similar_reviews(question, df):
    # Groq focuses on fast LLM inference and doesn't host embeddings, so score reviews locally with TF-IDF cosine similarity.
    docs = [tokenize(c) for c in df["comment"].tolist()]
    n_docs = len(docs)
    df_counts = Counter()
    for doc in docs:
        for term in set(doc):
            df_counts[term] += 1

    idf = {term: math.log((1 + n_docs) / (1 + count)) + 1.0 for term, count in df_counts.items()}

    def to_tfidf(tokens):
        counts = Counter(tokens)
        vec = {term: tf * idf[term] for term, tf in counts.items() if term in idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec

    q_vec = to_tfidf(tokenize(question))
    scores = []
    for doc in docs:
        d_vec = to_tfidf(doc)
        score = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        scores.append(score)

    scored = df.copy()
    scored["score"] = scores
    return scored.nlargest(TOP_K, "score")


st.title("Chat with your Zomato Reviews")
st.caption(f"Searching {NEW_REVIEWS} reviews, answering with {CHAT_MODEL} on Groq")


def ask_llm(question, top_reviews):
    context = ""

    for _, row in top_reviews.iterrows():
        context += f" ({row['city']}, {row['rating']} stars) {row['comment']}\n"

    system_prompt = (
        "Answer ONLY using the customer reviews provided. "
        "Be concise. If the reviews don't cover it, say so."
    )

    user_prompt = f"Questions: {question}\n\nReviews:\n{context}"

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


review_df = load_reviews()

question = st.text_input(
    "Ask a question about your reviews:",
    placeholder="e.g. What are the most common complaints about delivery?",
)

if question:
    top_reviews = find_similar_reviews(question, review_df)
    answer = ask_llm(question, top_reviews)

    st.markdown("**Answer:**")
    st.write(answer)

    with st.expander("Reviews used to build this answer"):
        st.dataframe(top_reviews[["city", "rating", "comment"]], hide_index=True)
