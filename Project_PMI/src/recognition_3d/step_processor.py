from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.BRepCheck import BRepCheck_Analyzer


def load_step(step_path):

    reader = STEPControl_Reader()

    status = reader.ReadFile(str(step_path))

    if status != IFSelect_RetDone:
        raise RuntimeError("STEP file could not be loaded")

    reader.TransferRoots()

    shape = reader.OneShape()

    if shape.IsNull():
        raise RuntimeError("Empty STEP geometry")

    analyzer = BRepCheck_Analyzer(shape)

    print("STEP loaded successfully")
    print("Geometry valid:", analyzer.IsValid())

    return shape