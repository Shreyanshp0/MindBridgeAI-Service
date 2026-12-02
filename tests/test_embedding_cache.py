from app.rag_store import QueryEmbeddingCache


def test_query_embedding_cache_normalizes_keys_and_enforces_lru_and_ttl():
    now = [0.0]
    cache = QueryEmbeddingCache(max_size=2, ttl_s=10, clock=lambda: now[0])
    calls = []

    def embed(value):
        calls.append(value)
        return [float(len(calls))]

    assert cache.get_or_compute("  Study   PLAN ", lambda: embed("first")) == [1.0]
    assert cache.get_or_compute("study plan", lambda: embed("normalized")) == [1.0]
    cache.get_or_compute("second", lambda: embed("second"))
    cache.get_or_compute("study plan", lambda: embed("should stay recent"))
    cache.get_or_compute("third", lambda: embed("third"))
    cache.get_or_compute("second", lambda: embed("evicted"))
    assert len(calls) == 4

    now[0] = 11.0
    cache.get_or_compute("study plan", lambda: embed("expired"))
    assert len(calls) == 5
