"""混合召回：BM25（关键词）+ 向量（语义），RRF 融合排名。

为什么不把两路分数加权相加：BM25 分数无上界、余弦在 [0,1]，量纲不同；
归一化系数又随语料变化。RRF 只用排名，天然免疫量纲。
"""

from functools import lru_cache

from .rag import build_index
from .rag import search as vector_search

RRF_K = 10

# 向量阈值：正例最低 0.687 / 负例最高 0.508，取中点
MIN_VEC_SCORE = 0.60

# BM25 只用于兜底"极短查询"（向量分天然偏低）：
# 长查询的向量分足够可靠，而 bigram 在长查询上噪音大，不该让它参与拒答判定。
SHORT_QUERY_TOKENS = 2
BM25_MIN_PER_TOKEN_SHORT = 1.0


def _tokenize(text: str) -> list[str]:
    """中文用字符 bigram：零依赖，对 2-4 字短查询表现好。生产应换 jieba。"""
    cleaned = "".join(ch for ch in text if not ch.isspace())
    if len(cleaned) < 2:
        return [cleaned]
    return [cleaned[i : i + 2] for i in range(len(cleaned) - 1)] # 举例："年假有几天" → ['年假', '假有', '有几', '几天']


@lru_cache
def _bm25():
    from rank_bm25 import BM25Okapi

    chunks = build_index()[1]
    return BM25Okapi([_tokenize(c["text"]) for c in chunks]), tuple(chunks)


def search_mixed(query: str, top_k: int = 3) -> tuple[list[dict], str]:
    """返回 (命中列表, 判定原因)。原因写进日志，用于解释"为什么拒答"。"""
    bm25, chunks_tuple = _bm25()
    chunks = list(chunks_tuple)

    tokens = _tokenize(query)
    bm_scores = bm25.get_scores(tokens)
    bm_max = float(max(bm_scores)) if len(bm_scores) else 0.0
    bm_norm = bm_max / len(tokens) if tokens else 0.0

    vec_hits = vector_search(query, top_k=len(chunks))
    vec_top = vec_hits[0]["score"] if vec_hits else 0.0

    if vec_top < MIN_VEC_SCORE:
        rescued = (
            len(tokens) <= SHORT_QUERY_TOKENS
            and bm_norm >= BM25_MIN_PER_TOKEN_SHORT
        )
        if not rescued:
            return [], (
                f"both_weak(vec={vec_top:.3f}, bm25={bm_max:.2f}/{bm_norm:.2f}, "
                f"tokens={len(tokens)})"
            )

    fused: dict[int, float] = {}
    bm_order = sorted(range(len(chunks)), key=lambda i: -bm_scores[i])
    for rank, idx in enumerate(bm_order):
        if bm_scores[idx] <= 0:
            break
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

    for rank, hit in enumerate(vec_hits):
        fused[hit["idx"]] = fused.get(hit["idx"], 0.0) + 1.0 / (RRF_K + rank + 1)

    vec_map = {h["idx"]: h["score"] for h in vec_hits}
    top = sorted(fused, key=lambda i: -fused[i])[:top_k]

    hits = [
        {
            "doc": chunks[i]["doc"],
            "title": chunks[i]["title"],
            "text": chunks[i]["text"],
            "idx": i,
            "rrf": fused[i],
            "vec": vec_map.get(i, 0.0),
        }
        for i in top
    ]
    return hits, f"ok(vec={vec_top:.3f}, bm25={bm_max:.2f})"