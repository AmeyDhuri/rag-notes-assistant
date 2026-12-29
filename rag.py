import os
from pathlib import Path
import re

import chromadb
import httpx2
from dotenv import load_dotenv
from google import genai
from google.genai import errors


COLLECTION_NAME = "notes"
MAX_DISTANCE = 1.2
GEMINI_MODEL = "gemini-3.5-flash-lite"
SYSTEM_INSTRUCTION = (
    "Respond with exactly two labeled parts: 'From your notes:' "
    "and 'General knowledge:'. In 'From your notes:', only "
    "restate facts written in the retrieved paragraphs, with "
    "nothing added; if none were found, write "
    "'Nothing found'. In 'General knowledge:', add helpful "
    "information beyond the paragraphs. Use 3-5 simple "
    "sentences when the paragraphs support an answer. If "
    "unsure, say so instead of guessing."
)


def build_collection(notes_path: Path, database_path: Path):
    if not notes_path.is_file():
        raise SystemExit(f"Could not find {notes_path}")

    text = notes_path.read_text(encoding="utf-8").strip()
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    if not paragraphs:
        raise SystemExit("notes.txt does not contain any paragraphs.")

    client = chromadb.PersistentClient(path=str(database_path))

    for collection in client.list_collections():
        if collection.name == COLLECTION_NAME:
            client.delete_collection(COLLECTION_NAME)
            break

    collection = client.create_collection(name=COLLECTION_NAME)
    paragraph_ids = [str(number) for number in range(len(paragraphs))]
    collection.add(documents=paragraphs, ids=paragraph_ids)

    return collection


def retrieve_matches(question, collection):
    results = collection.query(
        query_texts=[question],
        n_results=min(3, collection.count()),
        include=["documents", "distances"],
    )

    return [
        (paragraph, distance)
        for paragraph, distance in zip(results["documents"][0], results["distances"][0])
        if distance <= MAX_DISTANCE
    ]


def generate_answer(question, matches, gemini_client):
    context = "\n\n".join(paragraph for paragraph, _ in matches) if matches else "Nothing found"
    response = gemini_client.interactions.create(
        model=GEMINI_MODEL,
        system_instruction=SYSTEM_INSTRUCTION,
        input=f"Retrieved paragraphs:\n{context}\n\nQuestion: {question}",
        store=False,
    )
    return response.output_text


def main():
    notes_path = Path(__file__).with_name("notes.txt")
    database_path = Path(__file__).with_name("chroma_db")

    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY in .env.")

    gemini_client = genai.Client(api_key=api_key)
    collection = build_collection(notes_path, database_path)

    while True:
        question = input("Ask a question (or type 'quit' to exit): ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue

        matches = retrieve_matches(question, collection)

        if matches:
            print("\nClosest paragraphs:")
            for paragraph, distance in matches:
                print(f"\nDistance: {distance:.4f}")
                print(paragraph)

        try:
            print("\nAnswer:")
            print(generate_answer(question, matches, gemini_client))
        except (errors.APIError, httpx2.HTTPError) as error:
            print(f"Gemini API request failed ({type(error).__name__}). Try again.")


if __name__ == "__main__":
    main()
