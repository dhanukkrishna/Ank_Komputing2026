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
Create a Virtual Environment
```powershell
python -m venv .venv
Activate it on Windows PowerShell:
.venv\Scripts\Activate.ps1
```
Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```
Configuration
The 2D recognition module uses an API-compatible Qwen endpoint.
Create a .env file in the project root:
```powershell
QWEN_API_KEY=your_api_key
QWEN_BASE_URL=https://your-api-endpoint/v1
QWEN_MODEL=your_model_name
```
Replace the example values with the credentials and model details provided by your API service.
Important: Never commit your API key or other credentials to GitHub. Keep .env in .gitignore.
The GCN checkpoint should also be placed at the path expected by the 3D recognition module. The current project configuration uses:
```powershell
models/gcn_mfcad.pt
```

Ensure that the checkpoint architecture, input feature order, and class mapping match the training configuration.

# Input Data 
| 2D Drawing | Images for VLM recognition |
| :--- | :--- |
| 3D STEP Model | For labels |

Running the Pipeline

Configure the input paths and model settings in main.py according to the current implementation.
```powershell
Run:
python main.py
```
The main script coordinates the processing stages:
1. 2D Drawing Recognition
2. 3D GCN Recognition
3. Analytical Geometry Extraction
4. Diameter Correspondence
5. Radius Correspondence
6. Unified PMI Integration
7. 3D Model Export
8. Visualization

# Visualization
<iframe src="Project_PMI/visualization/index.html" width="100%" height="600" style="border:1px solid #ddd; border-radius:8px;"></iframe>


Author:
```powershell
Dhanuk, K. (2026). Ank_Komputing2026: Project_PMI. GitHub.
```

