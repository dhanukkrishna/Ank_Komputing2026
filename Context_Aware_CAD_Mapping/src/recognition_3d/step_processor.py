
import json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from OCP.TopAbs import (
    TopAbs_FACE,
    TopAbs_EDGE,
    TopAbs_FORWARD,
    TopAbs_REVERSED,
    TopAbs_INTERNAL,
    TopAbs_EXTERNAL
)

from OCP.TopExp import TopExp
from OCP.TopTools import (
    TopTools_IndexedMapOfShape,
    TopTools_IndexedDataMapOfShapeListOfShape
)
from OCP.TopoDS import TopoDS

from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BSplineSurface,
    GeomAbs_BezierSurface,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_SurfaceOfExtrusion
)


# ============================================================
# 1. BASIC GEOMETRY CONVERSION
# ============================================================

def point_to_dict(point):
    return {
        "x": float(point.X()),
        "y": float(point.Y()),
        "z": float(point.Z())
    }


def direction_to_dict(direction):
    return {
        "x": float(direction.X()),
        "y": float(direction.Y()),
        "z": float(direction.Z())
    }


# ============================================================
# 2. FACE ORIENTATION
# ============================================================

def get_face_orientation(face):

    orientation = face.Orientation()

    orientation_map = {
        TopAbs_FORWARD: "forward",
        TopAbs_REVERSED: "reversed",
        TopAbs_INTERNAL: "internal",
        TopAbs_EXTERNAL: "external"
    }

    return orientation_map.get(orientation, "unknown")


# ============================================================
# 3. SURFACE TYPE IDENTIFICATION
# ============================================================

def get_surface_type(surface_type):

    surface_types = {
        GeomAbs_Plane: "plane",
        GeomAbs_Cylinder: "cylinder",
        GeomAbs_Cone: "cone",
        GeomAbs_Sphere: "sphere",
        GeomAbs_Torus: "torus",
        GeomAbs_BSplineSurface: "bspline",
        GeomAbs_BezierSurface: "bezier",
        GeomAbs_SurfaceOfRevolution: "surface_of_revolution",
        GeomAbs_SurfaceOfExtrusion: "surface_of_extrusion"
    }

    return surface_types.get(surface_type, "other")


# ============================================================
# 4. SURFACE PARAMETER BOUNDS
# ============================================================

def extract_surface_bounds(adaptor):

    return {
        "u_min": float(adaptor.FirstUParameter()),
        "u_max": float(adaptor.LastUParameter()),
        "v_min": float(adaptor.FirstVParameter()),
        "v_max": float(adaptor.LastVParameter())
    }


# ============================================================
# 5. EXTRACT SURFACE PARAMETERS
# ============================================================

def extract_surface_parameters(adaptor, surface_type):

    parameters = {}

    try:

        if surface_type == GeomAbs_Plane:

            plane = adaptor.Plane()

            parameters = {
                "normal": direction_to_dict(
                    plane.Axis().Direction()
                )
            }

        elif surface_type == GeomAbs_Cylinder:

            cylinder = adaptor.Cylinder()
            axis = cylinder.Axis()

            parameters = {
                "radius": float(cylinder.Radius()),
                "axis_origin": point_to_dict(axis.Location()),
                "axis_direction": direction_to_dict(axis.Direction())
            }

        elif surface_type == GeomAbs_Cone:

            cone = adaptor.Cone()
            axis = cone.Axis()

            parameters = {
                "semi_angle_radians": float(cone.SemiAngle()),
                "reference_radius": float(cone.RefRadius()),
                "axis_origin": point_to_dict(axis.Location()),
                "axis_direction": direction_to_dict(axis.Direction())
            }

        elif surface_type == GeomAbs_Sphere:

            sphere = adaptor.Sphere()

            parameters = {
                "radius": float(sphere.Radius()),
                "center": point_to_dict(sphere.Location())
            }

        elif surface_type == GeomAbs_Torus:

            torus = adaptor.Torus()

            parameters = {
                "major_radius": float(torus.MajorRadius()),
                "minor_radius": float(torus.MinorRadius()),
                "center": point_to_dict(torus.Location())
            }

    except Exception as error:

        parameters["parameter_extraction_error"] = str(error)

    return parameters


# ============================================================
# 6. FACE GEOMETRIC PROPERTIES
# ============================================================

def extract_face_properties(face):

    properties = GProp_GProps()

    BRepGProp.SurfaceProperties_s(
        face,
        properties
    )

    area = float(abs(properties.Mass()))

    centroid = point_to_dict(
        properties.CentreOfMass()
    )

    return {
        "area": area,
        "centroid": centroid
    }


# ============================================================
# 7. COUNT EDGES ON A FACE
# ============================================================

def count_face_edges(face):

    from OCP.TopExp import TopExp_Explorer

    explorer = TopExp_Explorer(
        face,
        TopAbs_EDGE
    )

    count = 0

    while explorer.More():

        count += 1
        explorer.Next()

    return count


# ============================================================
# 8. EXTRACT ALL B-REP FACES
# ============================================================

def extract_faces(shape):

    print("Extracting B-Rep faces...")

    face_map = TopTools_IndexedMapOfShape()

    TopExp.MapShapes_s(
        shape,
        TopAbs_FACE,
        face_map
    )

    faces = []

    for face_id in range(1, face_map.Extent() + 1):

        face = TopoDS.Face_s(
            face_map.FindKey(face_id)
        )

        face_record = {
            "face_id": face_id
        }

        try:

            adaptor = BRepAdaptor_Surface(
                face,
                True
            )

            surface_type = adaptor.GetType()

            surface_name = get_surface_type(
                surface_type
            )

            # Geometric properties
            geometry = extract_face_properties(face)

            # Surface parameters
            surface_parameters = extract_surface_parameters(
                adaptor,
                surface_type
            )

            # Surface parameter bounds
            surface_bounds = extract_surface_bounds(
                adaptor
            )

            # Cylindrical axial extent
            if surface_name == "cylinder":

                v_min = surface_bounds["v_min"]
                v_max = surface_bounds["v_max"]

                surface_parameters["axial_extent"] = {
                    "start": v_min,
                    "end": v_max,
                    "length": abs(v_max - v_min)
                }

            # Store extracted information
            face_record.update({

                "surface_type": surface_name,

                "orientation": get_face_orientation(face),

                "area": geometry["area"],

                "centroid": geometry["centroid"],

                "edge_count": count_face_edges(face),

                "surface_bounds": surface_bounds,

                "surface_parameters": surface_parameters

            })

        except Exception as error:

            face_record["extraction_error"] = str(error)

        faces.append(face_record)

    print(f"Extracted {len(faces)} faces.")

    return faces, face_map


# ============================================================
# 9. BUILD FACE ADJACENCY GRAPH
# ============================================================

def extract_face_adjacency(shape, face_map):

    print("Building face adjacency graph...")

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()

    TopExp.MapShapesAndAncestors_s(
        shape,
        TopAbs_EDGE,
        TopAbs_FACE,
        edge_face_map
    )

    shared_edge_counts = defaultdict(int)

    for edge_index in range(
        1,
        edge_face_map.Extent() + 1
    ):

        adjacent_face_list = edge_face_map.FindFromIndex(
            edge_index
        )

        adjacent_faces = []

        for face in adjacent_face_list:

            face_id = face_map.FindIndex(face)

            if face_id > 0:
                adjacent_faces.append(face_id)

        adjacent_faces = sorted(set(adjacent_faces))

        for face_a, face_b in combinations(adjacent_faces, 2):

            shared_edge_counts[(face_a, face_b)] += 1

    adjacency = []

    neighbors = defaultdict(set)

    for (face_a, face_b), shared_edges in shared_edge_counts.items():

        adjacency.append({

            "face_1": face_a,

            "face_2": face_b,

            "shared_edge_count": shared_edges

        })

        neighbors[face_a].add(face_b)
        neighbors[face_b].add(face_a)

    adjacency.sort(
        key=lambda item: (
            item["face_1"],
            item["face_2"]
        )
    )

    print(f"Created {len(adjacency)} adjacency relationships.")

    return adjacency, neighbors


# ============================================================
# 10. JSON SERIALIZATION SAFETY
# ============================================================

def make_json_serializable(obj):

    if isinstance(obj, set):

        return sorted(
            make_json_serializable(item)
            for item in obj
        )

    if isinstance(obj, tuple):

        return [
            make_json_serializable(item)
            for item in obj
        ]

    if isinstance(obj, list):

        return [
            make_json_serializable(item)
            for item in obj
        ]

    if isinstance(obj, dict):

        return {
            str(key): make_json_serializable(value)
            for key, value in obj.items()
        }

    return obj


# ============================================================
# 11. MAIN STEP ANALYSIS FUNCTION
# ============================================================

def analyze_step(step_shape, step_path, output_path):

    print("\nSTARTING 3D GEOMETRIC EXTRACTION")

    if step_shape.IsNull():

        raise ValueError(
            "The supplied STEP shape is null."
        )

    step_path = Path(step_path)
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # A. Extract faces
    # --------------------------------------------------------

    faces, face_map = extract_faces(step_shape)

    if not faces:

        raise RuntimeError(
            "No B-Rep faces were extracted from the STEP model."
        )

    # --------------------------------------------------------
    # B. Extract edges
    # --------------------------------------------------------

    edge_map = TopTools_IndexedMapOfShape()

    TopExp.MapShapes_s(
        step_shape,
        TopAbs_EDGE,
        edge_map
    )

    edge_count = edge_map.Extent()

    # --------------------------------------------------------
    # C. Build adjacency
    # --------------------------------------------------------

    adjacency, neighbors = extract_face_adjacency(
        step_shape,
        face_map
    )

    # --------------------------------------------------------
    # D. Add neighboring faces to each face
    # --------------------------------------------------------

    for face in faces:

        face_id = face["face_id"]

        face["adjacent_faces"] = sorted(
            list(
                neighbors.get(face_id, set())
            )
        )

    # --------------------------------------------------------
    # E. Surface type statistics
    # --------------------------------------------------------

    surface_counts = Counter(
        face.get("surface_type", "unknown")
        for face in faces
    )

    # --------------------------------------------------------
    # F. Create output structure
    # --------------------------------------------------------

    output_data = {

        "model_metadata": {

            "source_file": step_path.name,

            "coordinate_units": (
                "STEP native units; not inferred by this module"
            ),

            "face_count": len(faces),

            "edge_count": edge_count,

            "adjacency_count": len(adjacency)

        },

        "surface_type_counts": dict(surface_counts),

        "faces": faces,

        "face_adjacency": adjacency

    }

    # --------------------------------------------------------
    # G. JSON serialization
    # --------------------------------------------------------

    output_data = make_json_serializable(
        output_data
    )

    # --------------------------------------------------------
    # H. Save JSON
    # --------------------------------------------------------

    print("Saving 3D geometry JSON...")

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\n3D GEOMETRIC EXTRACTION COMPLETED")

    print("------------------------------------")

    print(f"Total faces       : {len(faces)}")
    print(f"Total edges       : {edge_count}")
    print(f"Adjacency pairs   : {len(adjacency)}")

    print("\nSurface type distribution:")

    for surface_type, count in surface_counts.items():

        print(f"  {surface_type:<25}: {count}")

    print("\nOutput saved to:")
    print(output_path)

    return output_data
