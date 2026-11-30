
from pathlib import Path
import sys
import time
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

import rag

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "evaluation" / "queries.csv"

# Load evaluation queries
df = pd.read_csv(CSV_PATH)

# Build the document index
rag.ingest()

correct = 0
reciprocal_ranks = []
latencies = []

for _, row in df.iterrows():
    query = row["query"]
    expected_source = row["expected_source"]

    start = time.perf_counter()
    results = rag.retrieve(query, k=3)
    latency = time.perf_counter() - start

    latencies.append(latency)

    retrieved_sources = [
        item["source"].replace(".txt", "")
        for item in results
    ]

    if retrieved_sources and retrieved_sources[0] == expected_source:
        correct += 1

    rank = next(
        (i + 1 for i, source in enumerate(retrieved_sources)
         if source == expected_source),
        None
    )

    reciprocal_ranks.append(1 / rank if rank else 0)

total = len(df)
accuracy = (correct / total) * 100
mrr = sum(reciprocal_ranks) / total
avg_latency = sum(latencies) / total

print("\nHYBRID SEARCH EVALUATION RESULTS")
print("--------------------------")
print("Total Queries:", total)
print(f"Top-1 Accuracy: {accuracy:.2f}%")
print(f"Mean Reciprocal Rank: {mrr:.4f}")
print(f"Average Retrieval Latency: {avg_latency:.4f} seconds")

# Save evaluation results
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

with open(RESULTS_DIR / "evaluation_report.txt", "w", encoding="utf-8") as file:
    file.write("HYBRID SEARCH EVALUATION REPORT\n")
    file.write("--------------------------------\n")
    file.write(f"Total Queries: {total}\n")
    file.write(f"Top-1 Accuracy: {accuracy:.2f}%\n")
    file.write(f"Mean Reciprocal Rank: {mrr:.4f}\n")
    file.write(f"Average Retrieval Latency: {avg_latency:.4f} seconds\n")

print("\nEvaluation report saved successfully.")