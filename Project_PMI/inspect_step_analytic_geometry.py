
import json
from pathlib import Path
from collections import Counter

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

DEFAULT_STEP = ROOT / "datasets" / "models_3d" / "model.STEP"
DEFAULT_OUTPUT = ROOT / "outputs" / "3d" / "analytic_geometry.json"


def extract_analytic_geometry(step_path, output_path=DEFAULT_OUTPUT):
    step_path = Path(step_path)
    output_path = Path(output_path)

    if not step_path.is_file():
        raise FileNotFoundError(f"STEP file not found: {step_path}")

    print(f"Loading STEP: {step_path}")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))

    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {step_path}")

    reader.TransferRoots()
    shape = reader.OneShape()

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    faces = []
    face_id = 0

    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        surface = BRepAdaptor_Surface(face, True)

        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)

        center = props.CentreOfMass()

        record = {
            "face_id": face_id,
            "surface_type": "unknown",
            "area": float(props.Mass()),
            "centroid": [
                float(center.X()),
                float(center.Y()),
                float(center.Z())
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
                "radius": float(cylinder.Radius()),
                "axis_origin": [
                    float(location.X()),
                    float(location.Y()),
                    float(location.Z())
                ],
                "axis_direction": [
                    float(direction.X()),
                    float(direction.Y()),
                    float(direction.Z())
                ]
            })

        elif surface_type == GeomAbs_Plane:
            plane = surface.Plane()
            direction = plane.Axis().Direction()

            record.update({
                "surface_type": "plane",
                "normal": [
                    float(direction.X()),
                    float(direction.Y()),
                    float(direction.Z())
                ]
            })

        elif surface_type == GeomAbs_Torus:
            torus = surface.Torus()
            axis = torus.Axis()
            location = axis.Location()
            direction = axis.Direction()

            record.update({
                "surface_type": "torus",
                "major_radius": float(torus.MajorRadius()),
                "minor_radius": float(torus.MinorRadius()),
                "axis_origin": [
                    float(location.X()),
                    float(location.Y()),
                    float(location.Z())
                ],
                "axis_direction": [
                    float(direction.X()),
                    float(direction.Y()),
                    float(direction.Z())
                ]
            })

        elif surface_type == GeomAbs_Sphere:
            sphere = surface.Sphere()
            record.update({
                "surface_type": "sphere",
                "radius": float(sphere.Radius())
            })

        faces.append(record)
        face_id += 1
        explorer.Next()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(faces, file, indent=4, ensure_ascii=False)

    counts = Counter(face["surface_type"] for face in faces)

    print("\nAnalytic geometry extraction completed")
    print("Total faces:", len(faces))
    print("Surface distribution:", dict(counts))
    print("Saved:", output_path)

    return faces


if __name__ == "__main__":
    extract_analytic_geometry(DEFAULT_STEP, DEFAULT_OUTPUT)
