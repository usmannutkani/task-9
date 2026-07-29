from semantic_retrieval import SemanticRetrieval
from comparison import RetrievalComparison


def run_single_retrieval():
    print("=" * 60)
    print("Single Retrieval Demo")
    print("=" * 60)
    retriever = SemanticRetrieval(n_components=20)
    retriever.load_documents("data/documents.json").build_index()
    queries = [
        "How do neural networks work?",
        "What is semantic search?",
        "Tell me about clustering"
    ]
    for query in queries:
        results = retriever.retrieve(query, top_k=3, threshold=0.3)
        print(f"\nQuery: {query}")
        if not results:
            print("  No results above threshold.")
        for r in results:
            print(f"  ({r['similarity']:.4f}) {r['title']}")
    return retriever


def run_comparison():
    print("\n" + "=" * 60)
    print("Retrieval Settings Comparison")
    print("=" * 60)
    queries = [
        "How do neural networks work?",
        "What is semantic search?",
        "Tell me about clustering methods"
    ]
    settings = [
        {
            "label": "Broad (5 components, top-5, threshold=0.1)",
            "n_components": 5,
            "top_k": 5,
            "threshold": 0.1,
            "sublinear_tf": True
        },
        {
            "label": "Precise (20 components, top-3, threshold=0.5)",
            "n_components": 20,
            "top_k": 3,
            "threshold": 0.5,
            "sublinear_tf": True
        }
    ]
    comp = RetrievalComparison(documents_path="data/documents.json")
    comp.compare_and_report(queries, settings, "comparison_report.txt")


if __name__ == "__main__":
    run_single_retrieval()
    run_comparison()
