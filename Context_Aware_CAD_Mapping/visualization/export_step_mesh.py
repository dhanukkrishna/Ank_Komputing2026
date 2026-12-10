import json
import sys
from pathlib import Path

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher,
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher,
)
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location


# ============================================================
# 1. PROJECT PATHS
# ============================================================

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


# ============================================================
# 2. MESH SETTINGS
# ============================================================

LINEAR_DEFLECTION = 0.15
ANGULAR_DEFLECTION = 0.25
RELATIVE_DEFLECTION = False
PARALLEL_MESHING = True


# ============================================================
# 3. OCP 8 FACE MAP
# ============================================================

def build_face_map(shape):
    """
    Build the canonical indexed face map.

    This must remain identical to the face-map construction
    in src/recognition_3d/step_processor.py.
    """
    face_map = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()

    TopExp.MapShapes_s(
        shape,
        TopAbs_FACE,
        face_map,
    )

    return face_map


# ============================================================
# 4. BASIC HELPERS
# ============================================================

def point_to_list(point):
    return [
        float(point.X()),
        float(point.Y()),
        float(point.Z()),
    ]


# ============================================================
# 5. FACE MESH EXTRACTION
# ============================================================

def export_face_meshes(shape):
    """
    Tessellate every B-Rep face separately.

    Face IDs are generated with the same OCP 8 indexed-map
    class and TopExp.MapShapes_s call used by step_processor.py.
    """

    if shape.IsNull():
        raise ValueError("Cannot mesh a null STEP shape.")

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
        raise RuntimeError(
            "OpenCascade meshing did not complete."
        )

    # Canonical face indexing.
    face_map = build_face_map(shape)

    face_meshes = []

    print(f"Faces found in STEP model: {face_map.Extent()}")

    for face_id in range(1, face_map.Extent() + 1):

        # OCP 8 downcast syntax: Face(), not Face_s().
        face = TopoDS.Face(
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

        for node_id in range(
            1,
            triangulation.NbNodes() + 1,
        ):
            point = triangulation.Node(node_id).Transformed(
                transformation
            )

            vertices.append(
                point_to_list(point)
            )

        triangles = []

        for triangle_id in range(
            1,
            triangulation.NbTriangles() + 1,
        ):
            n1, n2, n3 = triangulation.Triangle(
                triangle_id
            ).Get()

            # Reverse triangle winding for reversed faces.
            if face.Orientation() == TopAbs_REVERSED:
                n2, n3 = n3, n2

            # Convert 1-based OpenCascade node indices
            # to 0-based JavaScript-friendly indices.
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


# ============================================================
# 6. FACE ID VALIDATION
# ============================================================

def validate_face_ids(expected_faces, exported_faces):
    expected_ids = [
        face["face_id"] for face in expected_faces
    ]

    exported_ids = [
        face["face_id"] for face in exported_faces
    ]

    if expected_ids != exported_ids:
        missing = sorted(set(expected_ids) - set(exported_ids))
        extra = sorted(set(exported_ids) - set(expected_ids))

        raise RuntimeError(
            "Face ID mismatch between geometry extraction and mesh export.\n"
            f"Expected face count: {len(expected_ids)}\n"
            f"Exported face count: {len(exported_ids)}\n"
            f"Missing IDs: {missing}\n"
            f"Unexpected IDs: {extra}\n"
            "Do not use this mesh with the viewer until the mismatch is resolved."
        )

    return True


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("\nSTEP FACE MESH EXPORTER")
    print("=======================")

    if not STEP_PATH.exists():
        raise FileNotFoundError(
            f"STEP file not found: {STEP_PATH}"
        )

    if not GEOMETRY_JSON.exists():
        raise FileNotFoundError(
            "Run the main pipeline first. Missing geometry JSON: "
            f"{GEOMETRY_JSON}"
        )

    # A. Load geometry metadata.
    with GEOMETRY_JSON.open(
        "r",
        encoding="utf-8",
    ) as file:
        geometry_data = json.load(file)

    expected_faces = geometry_data.get("faces", [])

    if not expected_faces:
        raise RuntimeError(
            "Geometry JSON contains no face records."
        )

    # B. Load STEP using the project's existing loader.
    print("\nLoading STEP model...")

    shape, step_metadata = load_step(STEP_PATH)

    if shape is None or shape.IsNull():
        raise RuntimeError(
            "The STEP loader returned a null shape."
        )

    # C. Export face meshes.
    face_meshes = export_face_meshes(shape)

    # D. Validate that geometry and mesh face IDs match.
    validate_face_ids(
        expected_faces,
        face_meshes,
    )

    # E. Prepare output.
    output_data = {
        "schema_version": "1.0",
        "source_file": STEP_PATH.name,
        "face_count": len(face_meshes),

        "face_id_source": (
            "OCP 8 IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher "
            "with TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)"
        ),

        "mesh_settings": {
            "linear_deflection": LINEAR_DEFLECTION,
            "angular_deflection": ANGULAR_DEFLECTION,
            "relative_deflection": RELATIVE_DEFLECTION,
            "parallel_meshing": PARALLEL_MESHING,
        },

        "faces": face_meshes,
    }

    # F. Save output.
    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output_data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    # G. Summary.
    total_vertices = sum(
        face["vertex_count"]
        for face in face_meshes
    )

    total_triangles = sum(
        face["triangle_count"]
        for face in face_meshes
    )

    print("\nEXPORT COMPLETED")
    print("================")
    print(f"STEP file       : {STEP_PATH.name}")
    print(f"Faces exported  : {len(face_meshes)}")
    print(f"Total vertices  : {total_vertices}")
    print(f"Total triangles : {total_triangles}")
    print("Face IDs        : MATCHED")
    print(f"Output          : {OUTPUT_JSON}")


if __name__ == "__main__":
    main()