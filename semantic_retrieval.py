import json
import numpy as np
import faiss
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class SemanticRetrieval:
    def __init__(self, n_components: int = 100, sublinear_tf: bool = True):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            stop_words="english", sublinear_tf=sublinear_tf, max_features=5000
        )
        self.svd = None
        self.index = None
        self.documents = []
        self.doc_ids = set()
        self.embedding_dim = None

    def load_documents(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            docs = json.load(f)
        for doc in docs:
            if doc["id"] not in self.doc_ids:
                self.documents.append(doc)
                self.doc_ids.add(doc["id"])
        print(f"Loaded {len(self.documents)} documents (no duplicates)")
        return self

    def build_index(self):
        texts = [doc["text"] for doc in self.documents]
        tfidf = self.vectorizer.fit_transform(texts)
        n = min(self.n_components, tfidf.shape[0], tfidf.shape[1])
        self.svd = TruncatedSVD(n_components=n, random_state=42)
        embeddings = self.svd.fit_transform(tfidf).astype("float32")
        self.embedding_dim = embeddings.shape[1]
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)
        print(
            f"Index built with {self.index.ntotal} vectors "
            f"(dim={self.embedding_dim}, explained_var={self.svd.explained_variance_ratio_.sum():.3f})"
        )
        return self

    def _embed(self, texts: list[str]) -> np.ndarray:
        tfidf = self.vectorizer.transform(texts)
        vec = self.svd.transform(tfidf).astype("float32")
        faiss.normalize_L2(vec)
        return vec

    def retrieve(self, query: str, top_k: int = 5, threshold: float = 0.0) -> list[dict]:
        query_emb = self._embed([query])
        scores, indices = self.index.search(query_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if score < threshold:
                continue
            if idx == -1:
                continue
            doc = self.documents[idx]
            results.append({**doc, "similarity": round(float(score), 4)})
        return results

    def load_or_build_index(self, index_path: str, documents_path: str):
        idx_file = Path(index_path)
        if idx_file.exists():
            self.index = faiss.read_index(str(idx_file))
            self.documents = self._load_json(documents_path)
            self.doc_ids = {d["id"] for d in self.documents}
            print(f"Loaded existing index from {index_path}")
            return self
        self.load_documents(documents_path)
        self.build_index()
        faiss.write_index(self.index, str(idx_file))
        print(f"Saved index to {index_path}")
        return self

    @staticmethod
    def _load_json(path: str) -> list:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
