"""
Command line runner for the Music Recommender (RAG version).

Accepts a natural language query and uses Claude to recommend songs
from the catalog using Retrieval-Augmented Generation.
"""

from src.rag_recommender import rag_recommend


def main() -> None:
    print("Music Recommender")
    print("-" * 40)
    user_query = input("What kind of music are you looking for? ")
    print("\nFinding recommendations...\n")
    result = rag_recommend(user_query, "data/songs.csv", k=5)
    print(result)


if __name__ == "__main__":
    main()
