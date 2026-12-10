import json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCP.BRepGProp import BRepGProp
from OCP.BRep import BRep_Tool
from OCP.GProp import GProp_GProps

from OCP.TopAbs import (
    TopAbs_FACE,
    TopAbs_EDGE,
    TopAbs_VERTEX,
    TopAbs_WIRE,
    TopAbs_FORWARD,
    TopAbs_REVERSED,
    TopAbs_INTERNAL,
    TopAbs_EXTERNAL,
)

from OCP.TopExp import TopExp, TopExp_Explorer

# OCP 8 collection classes
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher,
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher,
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
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_Line,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_Hyperbola,
    GeomAbs_Parabola,
    GeomAbs_BezierCurve,
    GeomAbs_BSplineCurve,
    GeomAbs_OffsetCurve,
)


# ============================================================
# 1. OCP 8 TOPOLOGY MAP HELPERS
# ============================================================

def new_shape_map():
    """Create an OCP 8 indexed map of TopoDS shapes."""
    return IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()


def new_edge_face_map():
    """Create an OCP 8 indexed map: edge -> list of adjacent faces."""
    return (
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()
    )


def map_subshapes(shape, shape_type):
    """
    Build an indexed subshape map.

    This exact method and ordering are also used by export_step_mesh.py.
    IDs are 1-based OpenCascade map indices.
    """
    shape_map = new_shape_map()
    TopExp.MapShapes_s(shape, shape_type, shape_map)
    return shape_map


def cast_face(shape):
    return TopoDS.Face(shape)


def cast_edge(shape):
    return TopoDS.Edge(shape)


def cast_vertex(shape):
    return TopoDS.Vertex(shape)


def cast_wire(shape):
    return TopoDS.Wire(shape)


# ============================================================
# 2. BASIC GEOMETRY HELPERS
# ============================================================

def point_to_dict(point):
    return {
        "x": float(point.X()),
        "y": float(point.Y()),
        "z": float(point.Z()),
    }


def direction_to_dict(direction):
    return {
        "x": float(direction.X()),
        "y": float(direction.Y()),
        "z": float(direction.Z()),
    }


def orientation_to_name(orientation):
    orientation_map = {
        TopAbs_FORWARD: "forward",
        TopAbs_REVERSED: "reversed",
        TopAbs_INTERNAL: "internal",
        TopAbs_EXTERNAL: "external",
    }
    return orientation_map.get(orientation, "unknown")


# ============================================================
# 3. SURFACE AND CURVE TYPE IDENTIFICATION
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
        GeomAbs_SurfaceOfExtrusion: "surface_of_extrusion",
    }
    return surface_types.get(surface_type, "other")


def get_curve_type(curve_type):
    curve_types = {
        GeomAbs_Line: "line",
        GeomAbs_Circle: "circle",
        GeomAbs_Ellipse: "ellipse",
        GeomAbs_Hyperbola: "hyperbola",
        GeomAbs_Parabola: "parabola",
        GeomAbs_BezierCurve: "bezier",
        GeomAbs_BSplineCurve: "bspline",
        GeomAbs_OffsetCurve: "offset",
    }
    return curve_types.get(curve_type, "other")


# ============================================================
# 4. SURFACE PARAMETERS
# ============================================================

def extract_surface_bounds(adaptor):
    return {
        "u_min": float(adaptor.FirstUParameter()),
        "u_max": float(adaptor.LastUParameter()),
        "v_min": float(adaptor.FirstVParameter()),
        "v_max": float(adaptor.LastVParameter()),
    }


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
                "axis_direction": direction_to_dict(axis.Direction()),
            }

        elif surface_type == GeomAbs_Cone:
            cone = adaptor.Cone()
            axis = cone.Axis()

            parameters = {
                "semi_angle_radians": float(cone.SemiAngle()),
                "reference_radius": float(cone.RefRadius()),
                "axis_origin": point_to_dict(axis.Location()),
                "axis_direction": direction_to_dict(axis.Direction()),
            }

        elif surface_type == GeomAbs_Sphere:
            sphere = adaptor.Sphere()

            parameters = {
                "radius": float(sphere.Radius()),
                "center": point_to_dict(sphere.Location()),
            }

        elif surface_type == GeomAbs_Torus:
            torus = adaptor.Torus()

            parameters = {
                "major_radius": float(torus.MajorRadius()),
                "minor_radius": float(torus.MinorRadius()),
                "center": point_to_dict(torus.Location()),
            }

    except Exception as error:
        parameters["parameter_extraction_error"] = str(error)

    return parameters


# ============================================================
# 5. FACE GEOMETRIC PROPERTIES
# ============================================================

def extract_face_properties(face):
    properties = GProp_GProps()

    BRepGProp.SurfaceProperties_s(
        face,
        properties,
    )

    return {
        "area": float(abs(properties.Mass())),
        "centroid": point_to_dict(
            properties.CentreOfMass()
        ),
    }


# ============================================================
# 6. VERTEX EXTRACTION
# ============================================================

def extract_vertices(vertex_map):
    vertices = []

    for vertex_id in range(1, vertex_map.Extent() + 1):
        vertex = cast_vertex(
            vertex_map.FindKey(vertex_id)
        )

        try:
            point = BRep_Tool.Pnt_s(vertex)

            vertices.append({
                "vertex_id": vertex_id,
                "point": point_to_dict(point),
            })

        except Exception as error:
            vertices.append({
                "vertex_id": vertex_id,
                "extraction_error": str(error),
            })

    return vertices


# ============================================================
# 7. EDGE GEOMETRY EXTRACTION
# ============================================================

def extract_edge_length(edge):
    properties = GProp_GProps()

    BRepGProp.LinearProperties_s(
        edge,
        properties,
    )

    return float(abs(properties.Mass()))


def extract_edge_vertices(edge, vertex_map):
    explorer = TopExp_Explorer(
        edge,
        TopAbs_VERTEX,
    )

    vertex_ids = []

    while explorer.More():
        vertex_shape = explorer.Current()
        vertex_id = vertex_map.FindIndex(vertex_shape)

        if vertex_id > 0:
            vertex_ids.append(vertex_id)

        explorer.Next()

    return list(dict.fromkeys(vertex_ids))


def extract_edge_curve_data(edge):
    data = {}

    try:
        adaptor = BRepAdaptor_Curve(edge)
        curve_type = adaptor.GetType()

        data["curve_type"] = get_curve_type(curve_type)

        data["parameter_bounds"] = {
            "first": float(adaptor.FirstParameter()),
            "last": float(adaptor.LastParameter()),
        }

        try:
            if curve_type == GeomAbs_Circle:
                circle = adaptor.Circle()

                data["curve_parameters"] = {
                    "radius": float(circle.Radius()),
                    "center": point_to_dict(circle.Location()),
                    "axis_direction": direction_to_dict(
                        circle.Axis().Direction()
                    ),
                }

            elif curve_type == GeomAbs_Line:
                line = adaptor.Line()

                data["curve_parameters"] = {
                    "origin": point_to_dict(line.Location()),
                    "direction": direction_to_dict(
                        line.Direction()
                    ),
                }

            elif curve_type == GeomAbs_Ellipse:
                ellipse = adaptor.Ellipse()

                data["curve_parameters"] = {
                    "major_radius": float(ellipse.MajorRadius()),
                    "minor_radius": float(ellipse.MinorRadius()),
                    "center": point_to_dict(ellipse.Location()),
                }

        except Exception as parameter_error:
            data["curve_parameter_error"] = str(parameter_error)

    except Exception as error:
        data["curve_type"] = "unknown"
        data["curve_extraction_error"] = str(error)

    return data


def get_adjacent_face_ids(edge, edge_face_map, face_map):
    """Return unique face IDs associated with an edge."""
    adjacent_face_ids = []

    map_index = edge_face_map.FindIndex(edge)

    if map_index > 0:
        face_list = edge_face_map.FindFromIndex(map_index)

        for face_shape in face_list:
            face_id = face_map.FindIndex(face_shape)

            if face_id > 0:
                adjacent_face_ids.append(face_id)

    return sorted(set(adjacent_face_ids))


def extract_edges(edge_map, vertex_map, edge_face_map, face_map):
    print("Extracting B-Rep edges...")

    edges = []

    for edge_id in range(1, edge_map.Extent() + 1):
        edge = cast_edge(
            edge_map.FindKey(edge_id)
        )

        edge_record = {
            "edge_id": edge_id,
        }

        try:
            edge_record["length"] = extract_edge_length(edge)

        except Exception as error:
            edge_record["length"] = None
            edge_record["length_extraction_error"] = str(error)

        edge_record.update(
            extract_edge_curve_data(edge)
        )

        edge_record["vertex_ids"] = extract_edge_vertices(
            edge,
            vertex_map,
        )

        edge_record["adjacent_face_ids"] = get_adjacent_face_ids(
            edge,
            edge_face_map,
            face_map,
        )

        edges.append(edge_record)

    print(f"Extracted {len(edges)} edges.")

    return edges


# ============================================================
# 8. FACE EXTRACTION
# ============================================================

def extract_faces(shape):
    print("Extracting B-Rep faces...")

    face_map = map_subshapes(
        shape,
        TopAbs_FACE,
    )

    faces = []

    for face_id in range(1, face_map.Extent() + 1):
        face = cast_face(
            face_map.FindKey(face_id)
        )

        face_record = {
            "face_id": face_id,
        }

        try:
            adaptor = BRepAdaptor_Surface(face, True)

            surface_type = adaptor.GetType()
            surface_name = get_surface_type(surface_type)

            geometry = extract_face_properties(face)

            surface_parameters = extract_surface_parameters(
                adaptor,
                surface_type,
            )

            surface_bounds = extract_surface_bounds(adaptor)

            if surface_name == "cylinder":
                v_min = surface_bounds["v_min"]
                v_max = surface_bounds["v_max"]

                surface_parameters["axial_extent"] = {
                    "start": v_min,
                    "end": v_max,
                    "length": abs(v_max - v_min),
                }

            face_record.update({
                "surface_type": surface_name,
                "orientation": orientation_to_name(
                    face.Orientation()
                ),
                "area": geometry["area"],
                "centroid": geometry["centroid"],
                "surface_bounds": surface_bounds,
                "surface_parameters": surface_parameters,
            })

        except Exception as error:
            face_record["extraction_error"] = str(error)

        faces.append(face_record)

    print(f"Extracted {len(faces)} faces.")

    return faces, face_map


# ============================================================
# 9. FACE BOUNDARY LOOP EXTRACTION
# ============================================================

def extract_face_boundary_loops(face_map, edge_map):
    print("Extracting face boundary loops...")

    face_boundaries = {}

    for face_id in range(1, face_map.Extent() + 1):
        face = cast_face(
            face_map.FindKey(face_id)
        )

        wire_explorer = TopExp_Explorer(
            face,
            TopAbs_WIRE,
        )

        loops = []
        all_edge_ids = []
        wire_index = 0

        while wire_explorer.More():
            wire_index += 1
            wire = cast_wire(wire_explorer.Current())

            edge_explorer = TopExp_Explorer(
                wire,
                TopAbs_EDGE,
            )

            loop_edges = []

            while edge_explorer.More():
                edge_occurrence = edge_explorer.Current()

                edge_id = edge_map.FindIndex(
                    edge_occurrence
                )

                if edge_id > 0:
                    loop_edges.append({
                        "edge_id": edge_id,
                        "orientation": orientation_to_name(
                            edge_occurrence.Orientation()
                        ),
                    })

                    all_edge_ids.append(edge_id)

                edge_explorer.Next()

            loops.append({
                "loop_id": wire_index,
                "edge_count": len(loop_edges),
                "edges": loop_edges,
            })

            wire_explorer.Next()

        face_boundaries[face_id] = {
            "boundary_loop_count": len(loops),
            "edge_ids": sorted(set(all_edge_ids)),
            "boundary_loops": loops,
        }

    return face_boundaries


# ============================================================
# 10. FACE ADJACENCY EXTRACTION
# ============================================================

def build_edge_face_map(shape):
    edge_face_map = new_edge_face_map()

    TopExp.MapShapesAndAncestors_s(
        shape,
        TopAbs_EDGE,
        TopAbs_FACE,
        edge_face_map,
    )

    return edge_face_map


def extract_face_adjacency(face_map, edge_map, edge_face_map):
    print("Building face adjacency graph...")

    shared_edges = defaultdict(list)
    edge_to_faces = {}

    for edge_id in range(1, edge_map.Extent() + 1):
        edge = edge_map.FindKey(edge_id)

        adjacent_face_ids = get_adjacent_face_ids(
            edge,
            edge_face_map,
            face_map,
        )

        edge_to_faces[edge_id] = adjacent_face_ids

        for face_a, face_b in combinations(
            adjacent_face_ids,
            2,
        ):
            shared_edges[(face_a, face_b)].append(edge_id)

    adjacency = []
    neighbors = defaultdict(set)

    for (face_a, face_b), edge_ids in shared_edges.items():
        edge_ids = sorted(set(edge_ids))

        adjacency.append({
            "face_1": face_a,
            "face_2": face_b,
            "shared_edge_count": len(edge_ids),
            "shared_edge_ids": edge_ids,
        })

        neighbors[face_a].add(face_b)
        neighbors[face_b].add(face_a)

    adjacency.sort(
        key=lambda item: (
            item["face_1"],
            item["face_2"],
        )
    )

    print(f"Created {len(adjacency)} adjacency relationships.")

    return adjacency, neighbors, edge_to_faces


# ============================================================
# 11. JSON SERIALIZATION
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
# 12. MAIN STEP ANALYSIS FUNCTION
# ============================================================

def analyze_step(step_shape, step_path, output_path):
    print("\nSTARTING 3D GEOMETRIC AND TOPOLOGICAL EXTRACTION")

    if step_shape.IsNull():
        raise ValueError("The supplied STEP shape is null.")

    step_path = Path(step_path)
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # A. Extract faces and create the canonical face map.
    faces, face_map = extract_faces(step_shape)

    if not faces:
        raise RuntimeError(
            "No B-Rep faces were extracted from the STEP model."
        )

    # B. Build canonical edge and vertex maps.
    edge_map = map_subshapes(
        step_shape,
        TopAbs_EDGE,
    )

    vertex_map = map_subshapes(
        step_shape,
        TopAbs_VERTEX,
    )

    # C. Build edge-to-face association.
    edge_face_map = build_edge_face_map(step_shape)

    # D. Extract vertices.
    vertices = extract_vertices(vertex_map)

    # E. Extract edges.
    edges = extract_edges(
        edge_map,
        vertex_map,
        edge_face_map,
        face_map,
    )

    # F. Extract face adjacency.
    adjacency, neighbors, edge_to_faces = extract_face_adjacency(
        face_map,
        edge_map,
        edge_face_map,
    )

    # G. Extract face boundary loops.
    face_boundaries = extract_face_boundary_loops(
        face_map,
        edge_map,
    )

    # H. Attach topology to each face.
    for face in faces:
        face_id = face["face_id"]

        boundary_data = face_boundaries.get(
            face_id,
            {
                "boundary_loop_count": 0,
                "edge_ids": [],
                "boundary_loops": [],
            },
        )

        face["adjacent_faces"] = sorted(
            neighbors.get(face_id, set())
        )

        face["edge_ids"] = boundary_data["edge_ids"]

        face["boundary_loop_count"] = (
            boundary_data["boundary_loop_count"]
        )

        face["boundary_loops"] = (
            boundary_data["boundary_loops"]
        )

        face["edge_count"] = len(face["edge_ids"])

    # I. Calculate statistics.
    surface_counts = Counter(
        face.get("surface_type", "unknown")
        for face in faces
    )

    curve_counts = Counter(
        edge.get("curve_type", "unknown")
        for edge in edges
    )

    boundary_loop_count = sum(
        face["boundary_loop_count"]
        for face in faces
    )

    # J. Create output JSON.
    output_data = {
        "schema_version": "2.0",

        "model_metadata": {
            "source_file": step_path.name,
            "coordinate_units": (
                "STEP native units; not inferred by this module"
            ),
            "face_count": len(faces),
            "edge_count": len(edges),
            "vertex_count": len(vertices),
            "boundary_loop_count": boundary_loop_count,
            "adjacency_count": len(adjacency),
        },

        "surface_type_counts": dict(surface_counts),
        "curve_type_counts": dict(curve_counts),

        "vertices": vertices,
        "edges": edges,
        "faces": faces,

        "face_adjacency": adjacency,

        "topology_notes": [
            "Face, edge, and vertex IDs are local indices generated during this STEP extraction.",
            "Edge IDs connect edge records, face boundary loops, and face adjacency records.",
            "Boundary loops preserve edge traversal order returned by the B-Rep wire explorer.",
            "A face may contain multiple boundary loops, including inner loops.",
            "STEP coordinate units are not inferred by this module.",
            "Geometric and topological data do not independently prove a manufacturing feature classification.",
        ],
    }

    output_data = make_json_serializable(output_data)

    # K. Save JSON.
    print("\nSaving enriched 3D geometry JSON...")

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output_data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    # L. Print summary.
    print("\n3D GEOMETRIC AND TOPOLOGICAL EXTRACTION COMPLETED")
    print("------------------------------------------------")

    print(f"Total faces          : {len(faces)}")
    print(f"Total edges          : {len(edges)}")
    print(f"Total vertices       : {len(vertices)}")
    print(f"Boundary loops       : {boundary_loop_count}")
    print(f"Adjacency pairs      : {len(adjacency)}")

    print("\nSurface type distribution:")
    for surface_type, count in sorted(surface_counts.items()):
        print(f"  {surface_type:<25}: {count}")

    print("\nEdge curve distribution:")
    for curve_type, count in sorted(curve_counts.items()):
        print(f"  {curve_type:<25}: {count}")

    print("\nOutput saved to:")
    print(output_path)

    return output_data