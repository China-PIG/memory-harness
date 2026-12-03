"""The upstream ExpeL task retriever, with a pinned MPNet encoder."""

from importlib.metadata import version


MODEL = "sentence-transformers/all-mpnet-base-v2"
REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


class MpnetFaiss:
    def __init__(self):
        try:
            import faiss
            import numpy
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the ExpeL MPNet/FAISS extra with pip install -e '.[expel-faiss]'") from exc
        self.faiss, self.numpy = faiss, numpy
        self.encoder = SentenceTransformer(MODEL, revision=REVISION, device="cpu", model_kwargs={"use_safetensors": True})
        self.vectors = {}
        self.profile = dict(model=MODEL, revision=REVISION, index="IndexFlatL2", device="cpu",
                            packages={name: version(name) for name in ("faiss-cpu", "sentence-transformers", "torch")})

    def __call__(self, records, query, *, top_k):
        texts = [row["query"] for row in records]
        missing = [text for text in dict.fromkeys([*texts, query]) if text not in self.vectors]
        if missing:
            vectors = self.encoder.encode(missing, convert_to_numpy=True, show_progress_bar=False)
            self.vectors.update(zip(missing, vectors, strict=True))
        vectors = self.numpy.asarray([self.vectors[text] for text in texts], dtype="float32", order="C")
        index = self.faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        current = self.numpy.asarray([self.vectors[query]], dtype="float32", order="C")
        distances, positions = index.search(current, len(records))
        # Stable ties keep the same candidate order as the ledger across runs.
        ranked = sorted(zip(distances[0], positions[0], strict=True))[:top_k]
        return [dict(records[pos], rank=i, score=-float(distance))
                for i, (distance, pos) in enumerate(ranked, 1)]
