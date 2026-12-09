
import json
import sys
from pathlib import Path

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location

# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.input_loader import load_step

STEP_PATH = (
    PROJECT_ROOT / "datasets" / "models_3d" / "model.STEP"
)

GEOMETRY_JSON = (
    PROJECT_ROOT / "outputs" / "3d" / "3d_geometry.json"
)

OUTPUT_JSON = (
    PROJECT_ROOT / "outputs" / "3d" / "face_mesh.json"
)

# ------------------------------------------------------------
# MESH SETTINGS
# ------------------------------------------------------------

LINEAR_DEFLECTION = 0.15
ANGULAR_DEFLECTION = 0.25
RELATIVE_DEFLECTION = False
PARALLEL_MESHING = True


def point_to_list(point):
    return [
        float(point.X()),
        float(point.Y()),
        float(point.Z()),
    ]


def export_face_meshes(shape):
    """
    Tessellate each B-Rep face separately.

    IMPORTANT:
    Face IDs use the same TopExp.MapShapes_s ordering
    as src/recognition_3d/step_processor.py.
    """

    print("\nGenerating STEP face triangulation...")

    mesher = BRepMesh_IncrementalMesh(
        shape,
        LINEAR_DEFLECTION,
        RELATIVE_DEFLECTION,
        ANGULAR_DEFLECTION,
        PARALLEL_MESHING,
    )
    mesher.Perform()

    if not mesher.IsDone():
        raise RuntimeError("OpenCascade meshing did not complete.")

    # Use the exact same face-indexing method as step_processor.py.
    face_map = TopTools_IndexedMapOfShape()

    TopExp.MapShapes_s(
        shape,
        TopAbs_FACE,
        face_map,
    )

    face_meshes = []

    print(f"Faces found in STEP model: {face_map.Extent()}")

    for face_id in range(1, face_map.Extent() + 1):

        face = TopoDS.Face_s(
            face_map.FindKey(face_id)
        )

        location = TopLoc_Location()

        triangulation = BRep_Tool.Triangulation_s(
            face,
            location,
        )

        if triangulation is None or triangulation.NbNodes() == 0:
            raise RuntimeError(
                f"No triangulation generated for Face {face_id}."
            )

        transformation = location.Transformation()

        vertices = []

        for node_id in range(1, triangulation.NbNodes() + 1):
            point = triangulation.Node(node_id).Transformed(
                transformation
            )
            vertices.append(point_to_list(point))

        triangles = []

        for triangle_id in range(
            1,
            triangulation.NbTriangles() + 1,
        ):
            n1, n2, n3 = triangulation.Triangle(
                triangle_id
            ).Get()

            # Convert OpenCascade's 1-based indices
            # into zero-based JavaScript-friendly indices.
            if face.Orientation() == TopAbs_REVERSED:
                n2, n3 = n3, n2

            triangles.append([
                int(n1 - 1),
                int(n2 - 1),
                int(n3 - 1),
            ])

        face_meshes.append({
            "face_id": face_id,
            "vertices": vertices,
            "triangles": triangles,
            "vertex_count": len(vertices),
            "triangle_count": len(triangles),
        })

        print(
            f"Face {face_id:03d}: "
            f"{len(vertices)} vertices, "
            f"{len(triangles)} triangles"
        )

    return face_meshes


def main():

    print("\nSTEP FACE MESH EXPORTER")

    if not STEP_PATH.exists():
        raise FileNotFoundError(
            f"STEP file not found: {STEP_PATH}"
        )

    if not GEOMETRY_JSON.exists():
        raise FileNotFoundError(
            f"Run the main pipeline first. Missing: {GEOMETRY_JSON}"
        )

    # Load existing geometry metadata for ID validation.
    with GEOMETRY_JSON.open("r", encoding="utf-8") as file:
        geometry_data = json.load(file)

    expected_faces = geometry_data.get("faces", [])
    expected_face_ids = [
        face["face_id"] for face in expected_faces
    ]

    # Load the STEP model using your existing input loader.
    shape, step_metadata = load_step(STEP_PATH)

    # Tessellate every face.
    face_meshes = export_face_meshes(shape)

    exported_face_ids = [
        face["face_id"] for face in face_meshes
    ]

    # Validate exact face ID correspondence.
    if exported_face_ids != expected_face_ids:
        raise RuntimeError(
            "Face ID mismatch!\n"
            f"Geometry JSON IDs: {expected_face_ids}\n"
            f"Mesh export IDs:   {exported_face_ids}"
        )

    output_data = {
        "schema_version": "1.0",
        "source_file": STEP_PATH.name,
        "face_count": len(face_meshes),
        "face_id_source": (
            "TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)"
        ),
        "mesh_settings": {
            "linear_deflection": LINEAR_DEFLECTION,
            "angular_deflection": ANGULAR_DEFLECTION,
            "relative_deflection": RELATIVE_DEFLECTION,
        },
        "faces": face_meshes,
    }

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    total_vertices = sum(
        face["vertex_count"] for face in face_meshes
    )
    total_triangles = sum(
        face["triangle_count"] for face in face_meshes
    )

    print("\nEXPORT COMPLETED")
    print("----------------")
    print(f"STEP file       : {STEP_PATH.name}")
    print(f"Faces exported  : {len(face_meshes)}")
    print(f"Total vertices  : {total_vertices}")
    print(f"Total triangles : {total_triangles}")
    print(f"Face IDs        : MATCHED")
    print(f"Output          : {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
