
import time
from functools import lru_cache
from pinecone import Pinecone, ServerlessSpec
from app.config import settings


@lru_cache()
def clients():
    if not settings.pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is missing.")

    return Pinecone(api_key=settings.pinecone_api_key)


@lru_cache()
def ensure_index():
    pc = clients()

    if not pc.has_index(settings.pinecone_index):
        pc.create_index(
            name=settings.pinecone_index,
            dimension=1024,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    for _ in range(60):
        if pc.describe_index(
            settings.pinecone_index
        ).status["ready"]:
            return pc.Index(settings.pinecone_index)

        time.sleep(2)

    raise RuntimeError("Pinecone index is not ready.")


def embed(texts, input_type="passage"):
    pc = clients()

    response = pc.inference.embed(
        model=settings.embedding_model,
        inputs=texts,
        parameters={
            "input_type": input_type,
            "truncate": "END"
        }
    )

    return [item.values for item in response.data]


def search_kb(query, top_k=5):
    index = ensure_index()

    vector = embed(
        [query],
        input_type="query"
    )[0]

    result = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True
    )

    return [
        {
            "page": m.metadata.get("page"),
            "text": m.metadata.get("text", ""),
            "score": round(m.score, 3),
            "source": m.metadata.get(
                "file", "Medical reference PDF"
            )
        }
        for m in result.matches
        if m.metadata and m.score >= 0.30
    ]
