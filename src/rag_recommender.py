from sentence_transformers import SentenceTransformer, util
from src.recommender import load_songs

_model = None


def _get_model() -> SentenceTransformer:
    """
    Returns the shared SentenceTransformer instance, loading it on first call.
    Cached as a module-level singleton so the model is only initialised once per process.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _song_to_text(song: dict) -> str:
    """
    Serialises a song dict into a plain-text sentence for embedding.
    The model works on text, so all attributes are expressed as natural language
    rather than raw numbers to give the embeddings meaningful context.
    """
    return (
        f"{song['title']} by {song['artist']}, {song['genre']} genre, "
        f"{song['mood']} mood, energy {song['energy']}, "
        f"tempo {song['tempo_bpm']} bpm, valence {song['valence']}, "
        f"danceability {song['danceability']}, acousticness {song['acousticness']}"
    )


def _explain_song(song: dict) -> str:
    """
    Builds a human-readable explanation from a song's attribute values.
    Uses fixed thresholds to label each attribute (e.g. energy >= 0.75 → "high-energy").
    Only notable attributes are mentioned — mid-range values are omitted to keep the output concise.
    """
    descriptors = []

    if float(song["energy"]) >= 0.75:
        descriptors.append("high-energy")
    elif float(song["energy"]) <= 0.4:
        descriptors.append("low-energy")

    if float(song["tempo_bpm"]) >= 140:
        descriptors.append("fast tempo")
    elif float(song["tempo_bpm"]) <= 80:
        descriptors.append("slow tempo")

    if float(song["danceability"]) >= 0.75:
        descriptors.append("highly danceable")
    elif float(song["danceability"]) <= 0.4:
        descriptors.append("not very danceable")

    if float(song["acousticness"]) >= 0.7:
        descriptors.append("acoustic")
    elif float(song["acousticness"]) <= 0.15:
        descriptors.append("heavily produced")

    if float(song["valence"]) >= 0.75:
        descriptors.append("uplifting")
    elif float(song["valence"]) <= 0.35:
        descriptors.append("melancholic")

    genre = song["genre"].capitalize()
    mood = song["mood"]

    if descriptors:
        return f"{genre} track with a {mood} mood — {', '.join(descriptors)}."
    return f"{genre} track with a {mood} mood."


def rag_recommend(user_query: str, songs_path: str, k: int = 5) -> str:
    """
    Retrieves the top k songs that best match a natural language query.
    Embeds the full catalog and the query using a local sentence-transformers model,
    ranks results by cosine similarity, and returns a formatted string with scores and explanations.
    """
    model = _get_model()
    songs = load_songs(songs_path)

    song_texts = [_song_to_text(s) for s in songs]
    song_embeddings = model.encode(song_texts, convert_to_tensor=True)
    query_embedding = model.encode(user_query, convert_to_tensor=True)

    scores = util.cos_sim(query_embedding, song_embeddings)[0]
    top_indices = scores.argsort(descending=True)[:k].tolist()

    lines = [f"Top {k} recommendations for: \"{user_query}\"\n", "-" * 40]
    for rank, idx in enumerate(top_indices, start=1):
        song = songs[idx]
        score = scores[idx].item()
        lines.append(f"#{rank} {song['title']} by {song['artist']}")
        lines.append(f"    Match : {score:.2f}")
        lines.append(f"    Genre : {song['genre']} | Mood: {song['mood']}")
        lines.append(f"    Energy: {song['energy']} | Tempo: {song['tempo_bpm']} bpm | Danceability: {song['danceability']}")
        lines.append(f"    Why   : {_explain_song(song)}")
        lines.append("-" * 40)

    return "\n".join(lines)
