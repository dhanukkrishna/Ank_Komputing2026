
import json
from pathlib import Path

import trimesh

from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)


ROOT = Path(__file__).resolve().parents[2]

STEP_PATH = ROOT / "datasets" / "models_3d" / "model.STEP"
OUTPUT_DIR = ROOT / "outputs" / "visualization"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def surface_name(surface_type):
    names = {
        GeomAbs_Plane: "Plane",
        GeomAbs_Cylinder: "Cylinder",
        GeomAbs_Cone: "Cone",
        GeomAbs_Sphere: "Sphere",
        GeomAbs_Torus: "Torus",
    }
    return names.get(surface_type, "Other")


def get_surface_properties(face):
    adaptor = BRepAdaptor_Surface(face, True)
    surface_type = adaptor.GetType()

    result = {
        "surface_type": surface_name(surface_type),
        "radius": None,
    }

    try:
        if surface_type == GeomAbs_Cylinder:
            result["radius"] = float(adaptor.Cylinder().Radius())
        elif surface_type == GeomAbs_Sphere:
            result["radius"] = float(adaptor.Sphere().Radius())
        elif surface_type == GeomAbs_Torus:
            torus = adaptor.Torus()
            result["major_radius"] = float(torus.MajorRadius())
            result["minor_radius"] = float(torus.MinorRadius())
    except Exception:
        pass

    return result


def triangulate_face(face):
    location = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, location)

    if triangulation is None:
        return None, None

    transform = location.Transformation()

    vertices = []

    for i in range(1, triangulation.NbNodes() + 1):
        point = triangulation.Node(i)
        point.Transform(transform)

        vertices.append([
            point.X(),
            point.Y(),
            point.Z()
        ])

    triangles = []

    for i in range(1, triangulation.NbTriangles() + 1):
        triangle = triangulation.Triangle(i)

        try:
            a, b, c = triangle.Get()
        except Exception:
            a = triangle.Value(1)
            b = triangle.Value(2)
            c = triangle.Value(3)

        # Convert OCP's 1-based node indices to Python's 0-based indices.
        triangles.append([a - 1, b - 1, c - 1])

    # Reverse triangle winding for reversed faces.
    if face.Orientation() == TopAbs_REVERSED:
        triangles = [[a, c, b] for a, b, c in triangles]

    return vertices, triangles


def main():
    if not STEP_PATH.exists():
        raise FileNotFoundError(f"STEP file not found: {STEP_PATH}")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(STEP_PATH))

    if status != IFSelect_RetDone:
        raise RuntimeError("Could not read STEP file.")

    reader.TransferRoots()
    shape = reader.OneShape()

    # Generate triangulation on the complete shape.
    mesher = BRepMesh_IncrementalMesh(
        shape,
        0.5,       # linear deflection
        False,
        0.5,       # angular deflection
        True
    )
    mesher.Perform()

    scene = trimesh.Scene()
    metadata = {}

    
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    face_id = 0

    while explorer.More():
        current_face_id = face_id
        face = TopoDS.Face(explorer.Current())

        vertices, triangles = triangulate_face(face)

        if not vertices or not triangles:
            print(f"Skipping Face {current_face_id}: no triangulation")
            face_id += 1
            explorer.Next()
            continue

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=triangles,
            process=False
        )

        if mesh.is_empty:
            face_id += 1
            explorer.Next()
            continue

        mesh_name = f"face_{current_face_id:03d}"

        scene.add_geometry(
            mesh,
            geom_name=mesh_name,
            node_name=mesh_name
        )

        properties = get_surface_properties(face)

        metadata[str(current_face_id)] = {
            "face_id": current_face_id,
            "mesh_name": mesh_name,
            "surface_type": properties["surface_type"],
            "radius": properties["radius"],
            "triangle_count": len(triangles),
            "vertex_count": len(vertices),
        }

        print(
            f"Exported Face {current_face_id:02d}: "
            f"{properties['surface_type']}, "
            f"{len(triangles)} triangles"
        )

        face_id += 1
        explorer.Next()


    glb_path = OUTPUT_DIR / "model.glb"
    json_path = OUTPUT_DIR / "face_metadata.json"

    scene.export(str(glb_path), file_type="glb")

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nExport completed.")
    print(f"Faces traversed: {face_id}")
    print(f"GLB model: {glb_path}")
    print(f"Metadata: {json_path}")


if __name__ == "__main__":
    main()

