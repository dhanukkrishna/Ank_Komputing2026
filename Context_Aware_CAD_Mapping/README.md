# Context-Aware CAD Mapping

A drawing-to-CAD research pipeline combining **2D engineering-drawing understanding** with **3D STEP/B-Rep geometry analysis**. It extracts drawing annotations, analyzes STEP topology and geometry, identifies geometric and semantic manufacturing-feature candidates, and provides modules and saved results for drawing-to-CAD correspondence.

## Interactive environment

The animation below is the interactive environment GIF stored in this repository.

![Context-Aware CAD Mapping interactive environment](outputs/Interactive%20environment.gif)

[Open or download the GIF](outputs/Interactive%20environment.gif)

The viewer source is [visualization/index.html](visualization/index.html). It is a Three.js-based, three-panel workspace:

- **Left panel:** model metadata, drawing features and mappings, dimensions, GD&T annotations, manufacturing notes, other annotations, and recognition uncertainties.
- **Center viewport:** tessellated STEP B-Rep faces with rotate, pan, zoom, wireframe, reset, and face-selection controls.
- **Right inspector:** information about a selected drawing feature or CAD face, including candidate correspondence details.

The GIF is a recorded demonstration displayed as an animated image in this README; it is not the live viewer itself.

## Workflow

1. Load the 2D drawing image and 3D STEP model.
2. Analyze the drawing using the Qwen vision client and save recognized annotations as JSON.
3. Read the STEP model with OpenCascade and extract B-Rep geometry.
4. Generate geometric manufacturing-feature candidates.
5. Recognize semantic feature candidates using rule-based analysis.
6. Detect slot/groove candidates.
7. Use the mapping package for candidate generation, feature normalization, context reasoning, correspondence, and confidence assessment.
8. Inspect prepared geometry and mapping data in the browser viewer.

**Current implementation status:** The current main.py runs input loading, 2D recognition, 3D geometric extraction, geometric candidate extraction, semantic feature recognition, and slot recognition (steps 1–6). Mapping modules and saved mapping JSON results are present, but main.py does not orchestrate the full mapping sequence. The viewer also expects a generated face-mesh JSON file. These distinctions are documented below so the README does not imply that every stage runs automatically from one command.

## Repository structure

```text
Context_Aware_CAD_Mapping/
├── config.py
├── main.py
├── requirements.txt
├── test_api.py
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
│       ├── candidate_generator.py
│       ├── feature_normalizer.py
│       ├── context_reasoner.py
│       ├── correspondence.py
│       └── confidence.py
├── outputs/
│   ├── 2d/
│   │   └── 2d_annotations.json
│   ├── 3d/
│   │   ├── 3d_geometry.json
│   │   ├── manufacturing_features.json
│   │   ├── semantic_features.json
│   │   ├── slot_candidates.json
│   │   └── face_mesh.json       # generated locally for the viewer
│   ├── mapping/
│   │   ├── normalized_features.json
│   │   ├── candidate_correspondences.json
│   │   ├── context_reasoning.json
│   │   ├── final_correspondence.json
│   │   └── confidence_assessment.json
│   └── Interactive environment.gif
└── visualization/
    ├── index.html
    └── export_step_mesh.py
```

The exact contents of outputs/ can change as the pipeline is run. In the current checked-in tree, the GIF and the listed 2D, 3D, and mapping JSON results are present. outputs/3d/face_mesh.json is generated locally and is not currently checked in.

## Requirements and setup

The current requirements.txt contains Pillow, requests, python-dotenv, and cadquery-ocp.

Create and activate a virtual environment from the Context_Aware_CAD_Mapping directory.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Configure the Qwen vision API

Create a .env file in the project root, beside main.py:

```env
QWEN_API_URL=https://your-compatible-endpoint/v1/chat/completions
QWEN_API_KEY=your_api_key
QWEN_MODEL=your-vision-model
```

Use the endpoint, key, and model name supplied by your API provider. Keep .env private and never commit API keys to GitHub.

### Input files

The current main.py expects these exact paths:

- datasets/drawings_2d/drawing.png
- datasets/models_3d/model.STEP

Change the path constants in main.py if your files use different names or locations.

## Run the recognition pipeline

From the project directory:

```powershell
python main.py
```

The current entry point writes or updates:

| Output | Description |
|---|---|
| outputs/2d/2d_annotations.json | Recognized drawing annotations |
| outputs/3d/3d_geometry.json | Extracted STEP/B-Rep geometry |
| outputs/3d/manufacturing_features.json | Geometric manufacturing-feature candidates |
| outputs/3d/semantic_features.json | Rule-based semantic feature candidates |
| outputs/3d/slot_candidates.json | Slot/groove candidates |

## Generate the face mesh required by the viewer

The browser viewer loads outputs/3d/face_mesh.json. Generate this file after running main.py:

```powershell
python visualization/export_step_mesh.py
```

The exporter tessellates each STEP B-Rep face separately. It also checks that the exported face IDs match the IDs in 3d_geometry.json. Keeping this face indexing consistent allows the viewer to connect a selected mesh face with the geometry and mapping records.

## Launch the interactive viewer

The HTML viewer loads local JSON files using browser fetch() and imports Three.js modules from a CDN. Run it through a local HTTP server rather than opening index.html directly from the file system.

From the Context_Aware_CAD_Mapping directory:

```powershell
python -m http.server 8000
```

Open this address in your browser:

[http://localhost:8000/visualization/](http://localhost:8000/visualization/)

Stop the server with Ctrl+C.

### Files expected by the viewer

The current visualization/index.html requests:

- outputs/3d/face_mesh.json
- outputs/3d/3d_geometry.json
- outputs/3d/semantic_features.json
- outputs/mapping/final_correspondence.json
- outputs/2d/2d_annotations.json

If the viewer reports a loading error, check the browser developer console and network panel, then confirm that every requested file exists at the expected path. The current GitHub snapshot does not contain outputs/3d/face_mesh.json; generate it with the exporter command above. The mapping JSON is stored in the repository, but main.py does not regenerate the mapping outputs.

## Mapping and confidence interpretation

The mapping package separates candidate generation, normalization, context-based reasoning, correspondence, and confidence assessment. This structure can retain multiple plausible CAD candidates instead of forcing every drawing annotation to one face.

Confidence and rule-match values are **heuristic scores, not calibrated probabilities**. A high score is evidence for review, not proof that a drawing annotation and a CAD face represent the same manufacturing feature. Ambiguous, unmatched, and weakly supported cases should remain identifiable for engineering review.

The semantic recognizer produces rule-based manufacturing-feature interpretations from B-Rep geometry. Recognition results are candidates and should be validated against the source model and engineering drawing.

## Current scope and limitations

- The current entry point uses one drawing image and one STEP file at fixed paths.
- 2D recognition requires a compatible Qwen vision endpoint and valid API credentials.
- STEP geometry extraction and face meshing use OpenCascade through cadquery-ocp.
- Semantic feature recognition is rule-based and may need refinement for complex or interacting features.
- Mapping modules and saved mapping outputs exist, but the current main.py does not yet run the full mapping workflow.
- The viewer requires its expected JSON artifacts and a local HTTP server; it is not a hosted application.
- Native STEP AP242 PMI authoring/export is not implemented by the files documented here.

## Future development

- Integrate mapping modules into one reproducible pipeline entry point.
- Improve semantic machining-feature recognition and validate it across varied STEP models.
- Strengthen drawing-view registration and annotation-to-feature association.
- Preserve ambiguous and unmatched states with traceable evidence.
- Extend the viewer with more complete annotation overlays and bidirectional drawing/model interaction.
- Investigate native STEP AP242 PMI creation and associations to model geometry as a separate export stage.

## License and usage

Add a project license before redistributing this repository or its outputs. Ensure that drawings, STEP models, and API services are used in accordance with their respective permissions and terms.
