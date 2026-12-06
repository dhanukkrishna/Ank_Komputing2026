
import json
from pathlib import Path

from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Torus,
    GeomAbs_Sphere,
)
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps


ROOT = Path(__file__).resolve().parent

# Read the STEP path from the existing recognition output
with open(ROOT / "outputs/3d/3d_recognition.json", "r") as f:
    recognition = json.load(f)

step_path = ROOT / "datasets" / "models_3d" / "model.STEP"

if not step_path.exists():
    raise FileNotFoundError(f"STEP file not found: {step_path}")

print("Loading STEP:", step_path)

# Read STEP model
reader = STEPControl_Reader()

status = reader.ReadFile(str(step_path))

if status != IFSelect_RetDone:
    raise RuntimeError("Failed to read STEP file")

reader.TransferRoots()
shape = reader.OneShape()

# Extract faces
explorer = TopExp_Explorer(shape, TopAbs_FACE)

faces = []
face_id = 0

while explorer.More():

    face = TopoDS.Face(explorer.Current())
    surface = BRepAdaptor_Surface(face, True)

    # Calculate area and center of mass
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)

    area = props.Mass()
    center = props.CentreOfMass()

    record = {
        "face_id": face_id,
        "surface_type": "unknown",
        "area": area,
        "centroid": [
            center.X(),
            center.Y(),
            center.Z()
        ]
    }

    surface_type = surface.GetType()

    if surface_type == GeomAbs_Cylinder:

        cylinder = surface.Cylinder()
        axis = cylinder.Axis()
        location = axis.Location()
        direction = axis.Direction()

        record.update({
            "surface_type": "cylinder",
            "radius": cylinder.Radius(),
            "axis_origin": [
                location.X(),
                location.Y(),
                location.Z()
            ],
            "axis_direction": [
                direction.X(),
                direction.Y(),
                direction.Z()
            ]
        })

    elif surface_type == GeomAbs_Plane:

        plane = surface.Plane()
        direction = plane.Axis().Direction()

        record.update({
            "surface_type": "plane",
            "normal": [
                direction.X(),
                direction.Y(),
                direction.Z()
            ]
        })

    elif surface_type == GeomAbs_Torus:

        torus = surface.Torus()
        axis = torus.Axis()
        location = axis.Location()
        direction = axis.Direction()

        record.update({
            "surface_type": "torus",
            "major_radius": torus.MajorRadius(),
            "minor_radius": torus.MinorRadius(),
            "axis_origin": [
                location.X(),
                location.Y(),
                location.Z()
            ],
            "axis_direction": [
                direction.X(),
                direction.Y(),
                direction.Z()
            ]
        })

    elif surface_type == GeomAbs_Sphere:

        sphere = surface.Sphere()

        record.update({
            "surface_type": "sphere",
            "radius": sphere.Radius()
        })

    faces.append(record)

    face_id += 1
    explorer.Next()


# Save extracted geometry
output_dir = ROOT / "outputs/3d"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "analytic_geometry.json"

with open(output_path, "w") as f:
    json.dump(faces, f, indent=4)

print("\nAnalytic geometry extraction completed")
print("---------------------------------------")
print("Total faces:", len(faces))

from collections import Counter

counts = Counter(
    face["surface_type"] for face in faces
)

print("Surface distribution:", dict(counts))

print("\nCylindrical faces:")
for face in faces:
    if face["surface_type"] == "cylinder":
        print(
            f'Face {face["face_id"]}: '
            f'Radius={face["radius"]:.3f}, '
            f'Area={face["area"]:.3f}, '
            f'Axis={face["axis_direction"]}'
        )

print("\nSaved:", output_path)
