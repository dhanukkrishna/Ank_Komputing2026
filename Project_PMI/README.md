# 2D–3D CAD Product Manufacturing Information (PMI) Integration


An integrated pipeline for extracting, recognizing, and associating Product Manufacturing Information (PMI) from 2D engineering drawings and 3D STEP models.

The project combines Vision-Language Model (VLM)-based drawing interpretation, Graph Convolutional Network (GCN)-based 3D machining-feature recognition, geometric analysis, and correspondence algorithms to generate a unified PMI representation.

Project status: Research prototype — under active development.

Engineering drawings contain important manufacturing information, including dimensions, tolerances, geometric dimensioning and tolerancing (GD&T), datums, and annotations. Meanwhile, 3D CAD models contain geometric and topological information that describes the actual part.

This project aims to connect these two sources of information.

The proposed system processes:

2D engineering drawings: PDF or image-based drawings.

3D CAD models: STEP files, particularly AP214 exports.

Unified output: A structured representation associating drawing annotations with corresponding 3D geometric features.

# Technologies Used

| Technology | Purpose |
| :--- | :--- |
| Python | Main programming language |
| Qwen VLM | 2D engineering drawing recognition |
| OpenCascade / OCP | STEP file and B-Rep processing |
| PyTorch | Deep learning framework |
| GCN | 3D face-feature recognition |
| NumPy | Numerical operations |
| PyMuPDF | PDF processing |
| OpenCV | Image processing |
| Three.js | 3D visualization |
| GLB | 3D model exchange format |

# Installation
Clone the Repository 
```powershell
git clone https://github.com/dhanukkrishna/Ank_Komputing2026.git
Navigate to the project directory:
cd Ank_Komputing2026/Project_PMI
```

