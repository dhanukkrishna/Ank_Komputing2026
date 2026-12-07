import json

with open("outputs/3d/3d_recognition.json", "r") as f:
    data = json.load(f)

print("MODEL:", data.get("model"))
print("\nTOTAL FACES:", len(data["faces"]))

for face in data["faces"]:
    print("\n-----------------------------")
    print("Face ID:", face.get("face_id"))
    print("Surface:", face.get("surface_type"))
    print("Predicted class:", face.get("predicted_class_name"))
    print("Confidence:", face.get("confidence"))
    print("Geometry:", face.get("geometry"))