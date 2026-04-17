from rag.retriever import retrieve_books
from rag.generator import generate_recommendation

def recommend_musics(query):
    documents, metadatas = retrieve_books(query)

    if not documents:
        return "Sorry, I couldn't find relevant musics."

    response = generate_recommendation(query, documents, metadatas)
    return response


if __name__ == "__main__":
    while True:
        user_query = input("\nAsk for music recommendations (or type 'exit'): ")

        if user_query.lower() == "exit":
            break

        answer = recommend_musics(user_query)
        print("\n✨ Recommendations:\n")
        print(answer)
