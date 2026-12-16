import rag

def fake_embed(text):
    return [text.lower().count("leave"), text.lower().count("fee"), 0.1]

def test_chunk_covers_text():
    pieces = rag.chunk("x" * 2000)
    assert len(pieces) == 3 and all(len(p) <= 800 for p in pieces)
    assert rag.chunk("") == []

def test_search_and_second_retrieval(monkeypatch):
    monkeypatch.setattr(rag, "embed", fake_embed)
    monkeypatch.setattr(rag, "embed_many", lambda texts: [fake_embed(t) for t in texts])
    store = rag.VectorStore()
    store.add("leave.txt", "leave policy: 12 days")
    store.add("fee.txt", "fee is due in June")
    assert store.search("fee", k=1)[0][0] == "fee.txt"
    replies = iter(["fee", "leave", "final answer"])
    monkeypatch.setattr(rag, "ask", lambda p: next(replies))
    reply, _, queries = rag.answer(store, "q", [])
    assert reply == "final answer" and queries == ["fee", "leave"]

def test_embeddings_are_batched(monkeypatch):
    import gemini
    sizes = []
    def fake_post(path, body):
        sizes.append(len(body["requests"]))
        return {"embeddings": [{"values": [1.0]}] * len(body["requests"])}
    monkeypatch.setattr(gemini, "_post", fake_post)
    assert len(gemini.embed_many(["x"] * 250)) == 250
    assert sizes == [100, 100, 50]
