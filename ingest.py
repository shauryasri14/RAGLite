from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import json


model=SentenceTransformer("all-MiniLM-L6-v2")



def read_source(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        pages = [(page.extract_text() or "") for page in reader.pages]
        return "\n".join(pages)  # append every page, do not overwrite
    with open(path, encoding="utf-8") as f:
        return f.read()


def chunk(text,chunk_size=300,overlap=50):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
        if i + chunk_size >= len(words):  # this chunk reached the end, stop
            break
    return chunks


def main():
    text = read_source("sample.pdf")
    print(f"Read {len(text.split())} words from {"sample.pdf"}")

    chunks = chunk(text)
    if not chunks:
        raise SystemExit("No text extracted. If this is a PDF, it may be a scanned image (needs OCR).")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode(chunks, normalize_embeddings=True).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine (vectors are normalized)
    index.add(vectors)  # add vectors FIRST...

    faiss.write_index(index, "index.faiss")  # ...then save
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f)

    print(f"Indexed {len(chunks)} chunks -> {"index.faiss"}, {"chunks.json"}")


if __name__ == "__main__":
    main()

