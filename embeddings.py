import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model once at module level (avoids reloading on every call)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Global ChromaDB in-memory client
chroma_client = chromadb.Client()
COLLECTION_NAME = "video_transcript"


def chunk_transcript(segments: list, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Chunk transcript segments into word-limited pieces with overlap.
    Preserves the timestamp of the first segment in each chunk.

    Returns:
        [{"text": "...", "timestamp": "MM:SS"}, ...]
    """
    chunks = []
    current_words = []
    current_timestamp = None
    word_count = 0

    for seg in segments:
        words = seg["text"].split()
        if current_timestamp is None:
            current_timestamp = seg["timestamp"]

        current_words.extend(words)
        word_count += len(words)

        if word_count >= chunk_size:
            chunk_text = " ".join(current_words)
            chunks.append({"text": chunk_text, "timestamp": current_timestamp})

            # Keep last `overlap` words for next chunk
            current_words = current_words[-overlap:]
            current_timestamp = seg["timestamp"]
            word_count = len(current_words)

    # Add remaining words as final chunk
    if current_words:
        chunks.append({
            "text": " ".join(current_words),
            "timestamp": current_timestamp
        })

    return chunks


def store_in_chromadb(chunks: list) -> chromadb.Collection:
    """
    Embed chunks and store in a fresh ChromaDB in-memory collection.
    Resets the collection each time (handles new video loads).
    """
    # Delete existing collection if it exists
    existing = [c.name for c in chroma_client.list_collections()]
    if COLLECTION_NAME in existing:
        chroma_client.delete_collection(COLLECTION_NAME)

    collection = chroma_client.create_collection(COLLECTION_NAME)

    texts = [chunk["text"] for chunk in chunks]
    timestamps = [chunk["timestamp"] for chunk in chunks]

    # Generate embeddings
    embeddings = model.encode(texts).tolist()

    # Store in ChromaDB
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"timestamp": ts} for ts in timestamps],
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    return collection


def retrieve_relevant_chunks(query: str, collection: chromadb.Collection, top_k: int = 4) -> list:
    """
    Embed the query and retrieve top_k most similar chunks from ChromaDB.

    Returns:
        [{"text": "...", "timestamp": "MM:SS"}, ...]
    """
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({
            "text": doc,
            "timestamp": meta["timestamp"]
        })

    return chunks


def process_and_store(segments: list) -> chromadb.Collection:
    """
    Full pipeline: chunk → embed → store.
    Handles short videos (under 2 min / few segments) by skipping chunking.
    """
    total_words = sum(len(s["text"].split()) for s in segments)

    if total_words < 300:
        # Short video: use full transcript as single chunk
        chunks = [{
            "text": " ".join(s["text"] for s in segments),
            "timestamp": segments[0]["timestamp"] if segments else "00:00"
        }]
    else:
        chunks = chunk_transcript(segments)

    return store_in_chromadb(chunks)