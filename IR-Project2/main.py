import math
from collections import defaultdict


# Preprocessing
def tokenize(text):
    return text.lower().split()

# Indexing
def build_index(documents):
    tf = []
    df = defaultdict(int)

    for doc in documents:
        terms = tokenize(doc)
        term_count = defaultdict(int)

        for term in terms:
            term_count[term] += 1

        tf.append(term_count)

        for term in term_count:
            df[term] += 1

    return tf, df

# TF-IDF computation
def compute_tfidf(tf, df, num_docs):
    tfidf = []

    for doc_tf in tf:
        doc_vector = {}
        for term, freq in doc_tf.items():
            idf = math.log(num_docs / df[term])
            doc_vector[term] = freq * idf
        tfidf.append(doc_vector)

    return tfidf

# Query processing
def process_query(query, df, num_docs):
    terms = tokenize(query)
    query_vector = defaultdict(int)

    for term in terms:
        query_vector[term] += 1

    for term in list(query_vector.keys()):
        if term in df:
            query_vector[term] *= math.log(num_docs / df[term])
        else:
            query_vector[term] = 0

    return query_vector

# Scoring
def score_documents(tfidf_docs, query_vector):
    scores = []

    for doc_vector in tfidf_docs:
        score = 0
        for term, weight in query_vector.items():
            score += doc_vector.get(term, 0) * weight
        scores.append(score)

    return scores

# Main
def main():
    with open("documents.txt", "r", encoding="utf-8") as f:
        documents = [line.strip() for line in f if line.strip()]

    tf, df = build_index(documents)
    tfidf_docs = compute_tfidf(tf, df, len(documents))

    query = input("Enter your query: ")
    query_vector = process_query(query, df, len(documents))

    scores = score_documents(tfidf_docs, query_vector)

    ranked_docs = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )

    print("\nSearch Results:")
    for doc_id, score in ranked_docs:
        if score > 0:
            print(f"Doc {doc_id + 1} | Score: {score:.3f}")



if __name__ == "__main__":
    main()