
# src/recognition_3d/step_processor.py

from pathlib import Path

from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone

from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE
from OCP.TopoDS import TopoDS

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BSplineSurface,
)

from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib


SURFACE_TYPES = [
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "bspline",
    "other"
]


class STEPProcessor:

    def __init__(self, step_path):

        self.step_path = Path(step_path)

        if not self.step_path.exists():
            raise FileNotFoundError(self.step_path)

        self.shape = None
        self.faces = []
        self.face_data = []
        self.adjacency = []

    def load_step(self):

        reader = STEPControl_Reader()

        status = reader.ReadFile(str(self.step_path))

        if status != IFSelect_RetDone:
            raise RuntimeError(
                f"Failed to read STEP file: {self.step_path}"
            )

        reader.TransferRoots()
        self.shape = reader.OneShape()

        if self.shape.IsNull():
            raise RuntimeError("STEP file contains an empty shape.")

        return self.shape

    @staticmethod
    def get_surface_type(face):

        surface = BRepAdaptor_Surface(face)
        surface_type = surface.GetType()

        mapping = {
            GeomAbs_Plane: "plane",
            GeomAbs_Cylinder: "cylinder",
            GeomAbs_Cone: "cone",
            GeomAbs_Sphere: "sphere",
            GeomAbs_Torus: "torus",
            GeomAbs_BSplineSurface: "bspline",
        }

        return mapping.get(surface_type, "other")

    @staticmethod
    def get_area(face):

        properties = GProp_GProps()

        BRepGProp.SurfaceProperties_s(
            face,
            properties
        )

        return float(properties.Mass())

    @staticmethod
    def get_centroid(face):

        properties = GProp_GProps()

        BRepGProp.SurfaceProperties_s(
            face,
            properties
        )

        center = properties.CentreOfMass()

        return [
            float(center.X()),
            float(center.Y()),
            float(center.Z())
        ]

    @staticmethod
    def get_bounding_box(face):

        bbox = Bnd_Box()

        BRepBndLib.Add_s(face, bbox)

        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

        return {
            "xmin": float(xmin),
            "ymin": float(ymin),
            "zmin": float(zmin),
            "xmax": float(xmax),
            "ymax": float(ymax),
            "zmax": float(zmax),

            "dx": float(xmax - xmin),
            "dy": float(ymax - ymin),
            "dz": float(zmax - zmin)
        }

    def extract_faces(self):

        if self.shape is None:
            self.load_step()

        self.faces = []
        self.face_data = []

        explorer = TopExp_Explorer(
            self.shape,
            TopAbs_FACE
        )

        face_id = 0

        while explorer.More():

            # Preserve original traversal order
            face = TopoDS.Face(explorer.Current())

            surface_type = self.get_surface_type(face)
            area = self.get_area(face)
            centroid = self.get_centroid(face)
            bbox = self.get_bounding_box(face)

            face_record = {
                "face_id": face_id,
                "surface_type": surface_type,
                "area": area,
                "centroid": centroid,
                "bbox": bbox
            }

            self.faces.append(face)
            self.face_data.append(face_record)

            face_id += 1
            explorer.Next()

        print(f"Extracted {len(self.faces)} faces.")

        return self.face_data

    def extract_adjacency(self):

        if not self.faces:
            self.extract_faces()

        edge_to_faces = {}

        for face_id, face in enumerate(self.faces):

            explorer = TopExp_Explorer(
                face,
                TopAbs_EDGE
            )

            while explorer.More():

                edge = explorer.Current()

                # IsSame compares the underlying topological edge
                found = False

                for existing_edge, connected_faces in edge_to_faces.values():

                    if edge.IsSame(existing_edge):
                        connected_faces.add(face_id)
                        found = True
                        break

                if not found:
                    key = len(edge_to_faces)

                    edge_to_faces[key] = (
                        edge,
                        {face_id}
                    )

                explorer.Next()

        adjacency = set()

        for edge, connected_faces in edge_to_faces.values():

            face_ids = sorted(connected_faces)

            for i in range(len(face_ids)):
                for j in range(i + 1, len(face_ids)):

                    adjacency.add(
                        (face_ids[i], face_ids[j])
                    )

        self.adjacency = sorted(adjacency)

        print(
            f"Extracted {len(self.adjacency)} face adjacencies."
        )

        return self.adjacency

    def process(self):

        self.load_step()
        self.extract_faces()
        self.extract_adjacency()

        return {
            "shape": self.shape,
            "faces": self.faces,
            "face_data": self.face_data,
            "adjacency": self.adjacency
        }
