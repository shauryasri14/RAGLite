import time
import faiss
import numpy as np
import ollama
import json
from sentence_transformers import SentenceTransformer

model=SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(question,top=5):
    q_vector = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(q_vector, top)

    retrieved_chunks = []

    for i in indices[0]:
        if i != -1:
            retrieved_chunks.append(chunks[i])

    return retrieved_chunks

def judge(question,gold_answer,generated_answer):
    prompt = f"""
You are evaluating the quality of an answer.

Question:
{question}

Expected answer:
{gold_answer}

Generated answer:
{generated_answer}

Give a score from 1 to 5:

1 = Completely incorrect
2 = Mostly incorrect
3 = Partially correct
4 = Mostly correct
5 = Fully correct

Return only the number.
    """
    response = ollama.chat(
        model="llama3",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    score = response["message"]["content"].strip()

    return int(score)


def evaluation():
    with open("evaluation.json","r") as f:
        evaluation_data=json.load(f)
    i=0
    hit_count=0
    reciprocal_rank_sum=0
    total_answerable = 0
    total_judge_score = 0
    judge_count = 0

    for items in evaluation_data:
        question=items["question"]
        gold_chunk_hint=items["gold_chunk_hint"]
        gold_answer=items["gold_answer"]
        generated_answer=answer(question)
        score=judge(question,gold_answer,generated_answer)
        total_judge_score += score
        judge_count += 1
        print(question)
        print("Generated",generated_answer)
        print("Score: ",score)
        if not items["answerable"]:
            continue

        total_answerable += 1

        gold_chunk_hint = items["gold_chunk_hint"]
        retrieved_chunks=retrieve(question,top=5)
        hit=False

        for rank,chunk in enumerate(retrieved_chunks):
            if gold_chunk_hint.lower() in chunk.lower():
                hit_count+=1
                reciprocal_rank_sum+=1/(rank+1)
                break

    hita5=hit_count/total_answerable
    MRR=reciprocal_rank_sum/total_answerable
    average_judge_score=total_judge_score/judge_count
    return hita5,MRR,average_judge_score


with open ("sample.txt","r") as s:
    text=s.read()

def chunk(text,chunk_size=300,overlap=50):
    words=text.split()
    chunks=[]
    i=0
    steps=chunk_size-overlap
    for i in range(0,len(words),steps):
        chunk1=" ".join(words[i:i+chunk_size])
        chunks.append(chunk1)
        if i+chunk_size>=len(words):
            break

    return chunks
chunks=chunk(text)

vectors=model.encode(chunks,normalize_embeddings=True)
vectors=np.array(vectors).astype("float32")
index=faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
faiss.write_index(index,"index.faiss")
json.dump(chunks,open("chunks.json","w"))
index=faiss.read_index("index.faiss")
chunks=json.load(open("chunks.json"))

def answer(c):
    start=time.perf_counter()
    q_vector=model.encode([c],normalize_embeddings=True).astype("float32")
    embed_ms=(time.perf_counter()-start)*1000

    top=5
    start=time.perf_counter()
    scores,indices=index.search(q_vector,top)
    search_ms= (time.perf_counter() - start) * 1000
    retrieved_chunks = []

    for i in indices[0]:
        if i != -1:
            retrieved_chunks.append(chunks[i])

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""Answer using only the context below.
If the answer isn't in the context, say you don't know.
Context:
{context}
Question: {c}"""

    start=time.perf_counter()
    response = ollama.chat(model="llama3", messages=[{"role": "user", "content": prompt}],
                           options={"num_ctx": 4096, "temperature": 0.1}, )
    llm_ms=(time.perf_counter()-start)*1000
    answer_text=response["message"]["content"]

    record = {
        "query": c,
        "top_score": float(scores[0][0]),
        "k": len(retrieved_chunks),
        "embed_ms": embed_ms,
        "search_ms": search_ms,
        "llm_ms": llm_ms,
        "prompt_tokens": response.get("prompt_eval_count"),
        "output_tokens": response.get("eval_count"),
        "answer": answer_text
    }

    with open("telemetry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    # print(json.dumps(record, indent=2))
    return answer_text

# def build_prompt(ques,context):
#     return f"""Answer using only the context below.
# If the answer isn't in the context, say you don't know.
# Context:
# {context}
# Question: {c}"""
hit_at_5, mrr, average_score = evaluation()

print("Hit@5:", hit_at_5)
print("MRR:", mrr)
print("Average Answer Score:", average_score)

def is_refusal(answer):
    refusal_words = [
        "i don't know",
        "not enough information",
        "cannot determine",
        "not provided in the context",
        "not mentioned in the context"
    ]

    answer = answer.lower()

    for word in refusal_words:
        if word in answer:
            return True

    return False

def refusal_accuracy():
    with open("evaluation.json", "r") as f:
        evaluation_data = json.load(f)

    total_unanswerable = 0
    correct_refusals = 0

    for item in evaluation_data:

        if item["answerable"]:
            continue

        total_unanswerable += 1

        question = item["question"]
        generated_answer = answer(question)

        if is_refusal(generated_answer):
            correct_refusals += 1

        print("Question:", question)
        print("Answer:", generated_answer)

    if total_unanswerable == 0:
        return 0

    return correct_refusals / total_unanswerable

refusal_score = refusal_accuracy()

print("Refusal Accuracy:", refusal_score)
while True:
    try:
        c=str(input("Enter you query: "))
        if c.lower()=="exit":
            break

        result=answer(c)
        print(result)

    except Exception as e:
        print(e)