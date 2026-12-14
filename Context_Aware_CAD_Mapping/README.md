# Context-Aware CAD Mapping

A drawing-linked CAD analysis pipeline that extracts information from a 2D engineering drawing and a 3D STEP model, recognizes manufacturing-feature candidates, and evaluates possible correspondences between drawing annotations and model geometry.

The project combines vision-based drawing interpretation, STEP B-Rep/topology extraction, semantic feature recognition, context-aware candidate ranking, and an interactive browser-based PMI inspection environment.

> **Scope note:** The Python pipeline generates recognition and correspondence data. The interactive viewer consumes those outputs and a separately generated face mesh. This branch documents drawing-linked inspection; native AP242 PMI authoring/export is not implemented in the workflow described here.

## 1. Objectives

- Extract geometric features, dimensions, GD&T annotations, text, and manufacturing notes from an engineering drawing.
- Localize drawing annotations with bounding boxes in the original image.
- Read STEP geometry and extract faces, edges, vertices, boundary loops, and adjacency.
- Recognize semantic 3D feature candidates such as holes, bosses, and slot/groove candidates.
- Generate possible 2D-to-3D correspondences.
- Evaluate candidates using geometric, topological, semantic, spatial, quantity, and symmetry context.
- Preserve alternatives and explicitly represent ambiguous or unsupported matches.
- Inspect drawing annotations and 3D B-Rep faces in a linked viewer.

## 2. Drawing-linked PMI viewer

Open the viewer source at [visualization/index.html](visualization/index.html). It provides three coordinated areas:

1. **Original drawing:** displays the engineering drawing and localized annotation regions, dimensions, GD&T, notes, and recognition uncertainties.
2. **3D viewport:** displays the STEP model as separately selectable B-Rep face meshes.
3. **Correspondence inspector:** displays candidate faces, mapping evidence, semantic feature information, and confidence/identifiability assessments.

### Interaction

- Select a localized drawing feature to highlight its candidate 3D faces.
- Select a 3D face to inspect drawing features whose candidate sets include that face.
- Inspect candidate alternatives and the evidence behind a correspondence.
- Reset the camera, clear the selection, or toggle wireframe display.

The viewer loads data from the outputs directory and the original drawing from datasets/drawings_2d/drawing.png. Serve it through a local HTTP server; do not open it directly using a file:// URL.

## 3. Pipeline

Run python main.py from the project root. The current pipeline executes these stages in dependency order:

| Stage | Process | Main output |
|---|---|---|
| 1 | Validate and load drawing and STEP model | Input metadata |
| 2 | Qwen Vision drawing annotation extraction | outputs/2d/2d_annotations.json |
| 3 | STEP B-Rep and topology extraction | outputs/3d/3d_geometry.json |
| 4 | Geometric feature candidate extraction | outputs/3d/manufacturing_features.json |
| 5 | Semantic 3D feature recognition | outputs/3d/semantic_features.json |
| 6 | Slot/groove candidate recognition | outputs/3d/slot_candidates.json |
| 7 | Normalize 2D and 3D features | outputs/mapping/normalized_features.json |
| 8 | Generate 2D–3D candidate pairs | outputs/mapping/candidate_correspondences.json |
| 9 | Context, topology, spatial, and semantic reasoning | outputs/mapping/context_reasoning.json |
| 10 | Rank correspondences and preserve ambiguity | outputs/mapping/final_correspondence.json |
| 11 | Assess evidence and identifiability | outputs/mapping/confidence_assessment.json |

A summary is written to outputs/pipeline_report.json.

## 4. Repository structure

```text
Context_Aware_CAD_Mapping/
├── config.py
├── main.py
├── requirements.txt
├── datasets/
│   ├── drawings_2d/
│   │   └── drawing.png
│   └── models_3d/
│       └── model.STEP
├── src/
│   ├── input_loader.py
│   ├── recognition_2d/
│   │   ├── drawing_analyzer.py
│   │   └── qwen_client.py
│   ├── recognition_3d/
│   │   ├── step_processor.py
│   │   ├── geometry_extractor.py
│   │   ├── semantic_feature_recognizer.py
│   │   └── slot_recognizer.py
│   └── mapping/
│       ├── feature_normalizer.py
│       ├── candidate_generator.py
│       ├── context_reasoner.py
│       ├── correspondence.py
│       └── confidence.py
├── outputs/
│   ├── 2d/
│   ├── 3d/
│   └── mapping/
└── visualization/
    ├── index.html
    └── export_step_mesh.py
```

Generated output files may already be present or may be created when the pipeline runs. The face mesh is generated separately for the viewer.

## 5. Requirements

- Python 3.10+ recommended
- Windows, Linux, or macOS
- A Qwen-compatible vision API endpoint and API key
- A supported STEP model and its corresponding engineering drawing

Python dependencies in requirements.txt:

- Pillow
- requests
- python-dotenv
- cadquery-ocp

The browser viewer imports Three.js modules from jsDelivr, so the browser needs internet access to load those modules.

## 6. Installation

### Windows PowerShell

Open PowerShell in the Context_Aware_CAD_Mapping directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is restricted, use the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 7. Configure the Qwen Vision API

Create a .env file in the project root. Keep this file private and do not commit API credentials.

```env
QWEN_API_URL=https://your-api-host/v1/chat/completions
QWEN_API_KEY=your_api_key
QWEN_MODEL=your_vision_model
```

QWEN_MODEL defaults to Inkling-2-Mini when omitted. The configured model and endpoint must support image input through the chat-completions request format used by src/recognition_2d/qwen_client.py.

## 8. Prepare input files

Place the corresponding files at these exact paths:

```text
datasets/
├── drawings_2d/
│   └── drawing.png
└── models_3d/
    └── model.STEP
```

The current main.py uses these fixed filenames. If you use different filenames or formats, update the path constants in main.py. The Qwen client currently sends the encoded image with a PNG data-URL prefix, so PNG is the safest input format for the existing implementation.

## 9. Run the pipeline

From the project root, with the virtual environment active and .env configured:

```powershell
python main.py
```

Or invoke the virtual environment explicitly:

```powershell
.\.venv\Scripts\python.exe main.py
```

The pipeline validates the inputs, runs the 2D and 3D recognition stages, normalizes their outputs, evaluates candidate correspondences, and writes a pipeline report.

## 10. Generate the 3D face mesh

The viewer requires outputs/3d/face_mesh.json. This file is generated by the separate mesh-export script; it is not created by main.py.

After the pipeline completes, run:

```powershell
python visualization/export_step_mesh.py
```

The exporter tessellates each STEP B-Rep face separately and checks that the exported face IDs match outputs/3d/3d_geometry.json. Keep the STEP model unchanged between pipeline execution and mesh export so face indexing remains consistent.

## 11. Launch the viewer

Start a local HTTP server from the project root:

```powershell
python -m http.server 8000
```

Open:

```text
http://localhost:8000/visualization/
```

The viewer expects these files:

```text
datasets/drawings_2d/drawing.png
outputs/2d/2d_annotations.json
outputs/3d/3d_geometry.json
outputs/3d/semantic_features.json
outputs/3d/face_mesh.json
outputs/mapping/normalized_features.json
outputs/mapping/final_correspondence.json
outputs/mapping/confidence_assessment.json
```

If the viewer reports a missing file, run the main pipeline and the face-mesh export step, then reload the page. Check the browser developer console and Network panel for failed requests.

## 12. Interpreting correspondence results

The system generates candidate correspondences; it does not treat every geometric resemblance as a confirmed match.

- **Candidate generation** proposes possible relationships between normalized drawing features and 3D features.
- **Context reasoning** evaluates geometry, topology, semantics, spatial relationships, and group-level evidence.
- **Final correspondence** ranks candidates and preserves alternatives.
- **Confidence assessment** separates evidence strength from mapping identifiability.

Important interpretation notes:

1. Scores are heuristic support or assessment indices, not calibrated probabilities.
2. A leading candidate is not automatically a confirmed match.
3. Ambiguous alternatives are retained instead of being arbitrarily resolved.
4. Group-level support uses evidence such as quantity agreement and spatial symmetry; it does not necessarily establish individual one-to-one assignments.
5. STEP units are currently treated as unverified by the pipeline. Dimensional comparison is therefore disabled rather than assumed.
6. Drawing recognition and annotation localization are model-generated estimates and should be checked against the source drawing.

## 13. Current scope and limitations

- The current input paths in main.py are fixed to one drawing and one STEP file.
- The 2D annotation stage depends on access to the configured vision API.
- Semantic feature recognizers produce candidates from available geometric and topological evidence; some interpretations may remain unresolved.
- The viewer requires all its JSON inputs and the separately generated face mesh.
- Face selection and drawing-to-face highlighting depend on consistent face IDs between STEP analysis and mesh export.
- The implemented workflow documented here generates correspondence and inspection data; native AP242 PMI authoring/export is not included.

## 14. Troubleshooting

| Issue | What to check |
|---|---|
| Missing input file | Confirm the exact drawing.png and model.STEP paths. |
| Qwen authentication error | Check QWEN_API_URL, QWEN_API_KEY, and API access. |
| Vision model rejects image input | Confirm that the selected model supports vision and that the endpoint accepts the request format. |
| STEP import or transfer failure | Verify the STEP file and the installed cadquery-ocp package. |
| Viewer reports missing face_mesh.json | Run python visualization/export_step_mesh.py after the pipeline. |
| Viewer cannot load JSON | Use python -m http.server 8000 and check paths and browser Network errors. |
| Drawing hotspots do not align | Check annotation bounding boxes and the normalized 0–1000 coordinate convention. |

## 15. Future development

Potential next steps include improving recognition for additional machining-feature classes, strengthening annotation-to-feature association, validating dimensional evidence once STEP units can be identified reliably, improving dimension and GD&T inspection, and developing a validated native PMI authoring/export workflow for STEP AP242.

## License

No license terms are specified in this project directory. Contact the repository owner before reusing or redistributing the project.
