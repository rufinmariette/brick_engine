from datetime import datetime

import numpy as np
import ollama
import pandas as pd

texts = [
    "plate 2 x 4",
    "brick 2 x 4",
    "plate 2 x 6",
    "Slope 45 2 x 2",
    "flat brick 2x4",
]

models = {
    "nomic-embed-text": {
        "document_prefix": "search_document: ",
        "query_prefix": "search_query: ",
    },
    "qllama/multilingual-e5-small:q4_k_m": {
        "document_prefix": "passage: ",
        "query_prefix": "query: ",
    },
}


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# for model in models.keys():
#     for prefix in [False, True]:
#
#         query = "brique plate 2 x 4"
#         embedded_query = ollama.embed(model=model, input=(models[model]["query_prefix"] if prefix else "") + query)
#         r = ollama.embed(model=model, input=[(models[model]["document_prefix"] if prefix else "") + text for text in texts])
#         similarities  = [(text, cosine_similarity(embedded_query.embeddings[0], embedding)) for text, embedding in zip(texts, r.embeddings)]
#         similarities = sorted(similarities, key=lambda x: x[1], reverse=True)
#         for (text, similarity) in similarities:
#             print(f"{text} : {similarity}")

parts = pd.read_csv("data/raw/parts.csv")[:500]


descriptions = []
for i in range(len(parts)):
    descriptions.append(" ".join([str(parts[col][i]) for col in parts.columns]))

for model in models.keys():
    print(f"MODEL {model} {'avec'} prefixe")
    start = datetime.now()
    r = ollama.embed(
        model=model, input=[(models[model]["document_prefix"]) + text for text in texts]
    )
    end = datetime.now()
    print(f"Durée {end - start}")
