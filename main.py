import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
model=SentenceTransformer("all-MiniLM-L6-v2")


with open ("sample.txt","r") as s:
    text=s.read()

def chunk(text,chunk_size=300,overlap=50):
    words=text.split()
    chunks=[]
    i=0
    while(i<len(words)):
        chunk=" ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i+=chunk_size-overlap
    return chunks
chunks=chunk(text)

vectors=model.encode(chunks,normalize_embeddings=True)
vectors=np.array(vectors).astype("float32")
index=faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

c=str(input("Enter you query: "))
q_vector=model.encode([c],normalize_embeddings=True).astype("float32")

top=3
scores,indices=index.search(q_vector,top)
retrieved_chunks=[]
for i in indices[0]:
    retrieved_chunks.append(chunks[i])


# response=ollama.chat(model="llama3",messages=[{"role":"user","content":prompt}])
for i in retrieved_chunks:
    print(i+"\n")