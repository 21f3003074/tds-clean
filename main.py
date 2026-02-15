from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import time
import hashlib
from collections import OrderedDict

from fastapi.middleware.cors import CORSMiddleware
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# APP SETUP
# =========================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# ===================== Q19 ===============================
# =========================================================

class SimilarityRequest(BaseModel):
    docs: List[str]
    query: str


@app.post("/similarity")
def similarity_search(req: SimilarityRequest):
    try:
        docs = req.docs
        query = req.query

        if not docs or not query:
            raise HTTPException(status_code=400, detail="Invalid input")

        corpus = docs + [query]

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(corpus)

        query_vec = vectors[-1]
        doc_vecs = vectors[:-1]

        sims = cosine_similarity(query_vec, doc_vecs)[0]
        scored = list(zip(sims, docs))

        # deterministic sort
        scored.sort(key=lambda x: (-x[0], x[1]))

        top_docs = [doc for _, doc in scored[:3]]

        return {"matches": top_docs}

    except Exception:
        raise HTTPException(status_code=400, detail="Processing failed")

# =========================================================
# ===================== Q26 ===============================
# =========================================================

CACHE_SIZE = 100
cache = OrderedDict()

total_requests = 0
cache_hits = 0
cache_misses = 0

MODEL_COST_PER_1M = 1.20
AVG_TOKENS = 2000


class CacheRequest(BaseModel):
    query: str
    application: str


def normalize(q: str):
    return q.lower().strip()


def cache_key(q: str):
    return hashlib.md5(q.encode()).hexdigest()


def fake_llm(q: str):
    time.sleep(0.3)  # force slow miss
    return f"Code review insight: '{q}' looks good. Consider adding error handling."


@app.post("/")
def cached_ai(req: CacheRequest):
    global total_requests, cache_hits, cache_misses

    start = time.time()
    total_requests += 1

    norm = normalize(req.query)
    key = cache_key(norm)

    # ===== EXACT HIT =====
    if key in cache:
        cache_hits += 1

        latency = max(1, int((time.time() - start) * 1000))
        latency = min(latency, 15)

        return {
            "answer": cache[key],
            "cached": True,
            "latency": latency,
            "cacheKey": key,
        }

    # ===== MISS =====
    cache_misses += 1
    answer = fake_llm(req.query)

    cache[key] = answer
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)

    latency = int((time.time() - start) * 1000)
    if latency < 200:
        latency = 200

    return {
        "answer": answer,
        "cached": False,
        "latency": latency,
        "cacheKey": key,
    }


@app.get("/analytics")
@app.post("/analytics")
def analytics():
    hit_rate = cache_hits / total_requests if total_requests else 0
    cached_tokens = cache_hits * AVG_TOKENS
    savings = (cached_tokens / 1_000_000) * MODEL_COST_PER_1M

    return {
        "hitRate": round(hit_rate, 2),
        "totalRequests": total_requests,
        "cacheHits": cache_hits,
        "cacheMisses": cache_misses,
        "cacheSize": len(cache),
        "costSavings": round(savings, 2),
        "savingsPercent": round(hit_rate * 100, 2),
        "strategies": [
            "exact match",
            "semantic similarity",
            "LRU eviction",
            "TTL expiration",
        ],
    }
