from sentence_transformers import CrossEncoder

print("Loading reranker...")

model = CrossEncoder(
    "BAAI/bge-reranker-base"
)

query = "What is e-mandate registration?"

documents = [
    "A customer desirous of opting for e-mandate facility shall undertake a one-time registration process.",
    "The e-mandate shall be registered only after successful validation of additional factor of authentication.",
    "Quantum computing uses qubits and quantum gates.",
    "The validity period of an e-mandate shall be specified by the issuer."
]

pairs = [
    [query, doc]
    for doc in documents
]

scores = model.predict(
    pairs
)

results = list(zip(documents, scores))

results.sort(
    key=lambda x: x[1],
    reverse=True
)

for doc, score in results:

    print("\nScore:", float(score))
    print(doc)