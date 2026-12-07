import json
from pathlib import Path

path = Path("outputs/3d/feature_graph.json")

with open(path, "r", encoding="utf-8") as f:
    graph = json.load(f)

print("Top-level type:", type(graph).__name__)

if isinstance(graph, dict):
    print("\nTop-level keys:", list(graph.keys()))

    for key, value in graph.items():
        print(f"\nKey: {key}")
        print("Type:", type(value).__name__)

        if isinstance(value, list):
            print("Count:", len(value))
            if value:
                print("First item:", value[0])

        elif isinstance(value, dict):
            print("Nested keys:", list(value.keys()))

        else:
            print("Value:", value)

elif isinstance(graph, list):
    print("Count:", len(graph))
    if graph:
        print("First item:", graph[0])