from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model=SentenceTransformer(
    "all-MiniLM-L6-v2"
)

prototype_texts=[
    "high tension action scene",
    "calm dialogue ending",
    "emotional confession",
    "scene transition",
    "comedic pause"
]

embeddings=model.encode(
    prototype_texts
)

dimension=embeddings.shape[1]

index=faiss.IndexFlatL2(
    dimension
)

index.add(
    np.array(
        embeddings,
        dtype=np.float32
    )
)

def classify_context(text):

    query=model.encode([text])

    distances,indices=index.search(
        np.array(
            query,
            dtype=np.float32
        ),
        1
    )

    return{
        "label":
        prototype_texts[
            indices[0][0]
        ],
        "distance":
        float(
            distances[0][0]
        )
    }