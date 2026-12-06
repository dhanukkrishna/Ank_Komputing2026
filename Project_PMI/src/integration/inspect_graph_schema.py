
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/3d/feature_graph.json"

with open(INPUT, "r", encoding="utf-8") as f:
    graph = json.load(f)

print("=" * 60)
print("FEATURE GRAPH STRUCTURE")
print("=" * 60)

print("\nTop-level type:", type(graph).__name__)

if isinstance(graph, dict):

    print("\nTop-level keys:", list(graph.keys()))

    for key, value in graph.items():
        print(f"\nKey: {key}")
        print("Value type:", type(value).__name__)

        if isinstance(value, dict):
            print("Sample:", list(value.items())[:3])

        elif isinstance(value, list):
            print("Number of entries:", len(value))
            print("First three entries:")
            for item in value[:3]:
                print(item)

elif isinstance(graph, list):

    print("\nNumber of entries:", len(graph))

    for item in graph[:5]:
        print(item)

print("\nInspection completed.")
