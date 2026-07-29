from semantic_retrieval import SemanticRetrieval


class RetrievalComparison:
    def __init__(self, documents_path: str):
        self.documents_path = documents_path

    def compare(self, queries: list[str], settings: list[dict]) -> str:
        reports = []
        for setting in settings:
            label = setting["label"]
            n_components = setting["n_components"]
            top_k = setting["top_k"]
            threshold = setting["threshold"]
            sublinear_tf = setting.get("sublinear_tf", True)
            retriever = SemanticRetrieval(
                n_components=n_components, sublinear_tf=sublinear_tf
            )
            retriever.load_documents(self.documents_path).build_index()
            lines = [f"=== Setting: {label} ==="]
            lines.append(f"  Components: {n_components}, Sublinear TF: {sublinear_tf}")
            lines.append(f"  Top-k: {top_k}, Threshold: {threshold}")
            lines.append("")
            for query in queries:
                results = retriever.retrieve(query, top_k=top_k, threshold=threshold)
                lines.append(f'Query: "{query}"')
                if not results:
                    lines.append("  No results above threshold.")
                else:
                    for r in results:
                        lines.append(f"  [{r['similarity']:.4f}] {r['title']}")
                lines.append("")
            reports.append("\n".join(lines))
        return "\n".join(reports)

    def compare_and_report(self, queries: list[str], settings: list[dict], output_path: str):
        report = self.compare(queries, settings)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Comparison report saved to {output_path}")
        print(report)
