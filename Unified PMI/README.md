# CAD–Drawing PMI Unification

A Python-based workflow for associating **Product and Manufacturing Information (PMI)** from a 2D engineering drawing with geometric and manufacturing-feature information extracted from a 3D CAD model.

The repository currently demonstrates the workflow using a **wall-bracket** example. It includes the 2D drawing data, 3D B-Rep/feature data, a Python correspondence pipeline, the unified JSON result, and an HTML viewer.

## Project objective

Engineering drawings describe a part through dimensions, geometric annotations, GD&T and title-block information. A 3D CAD model represents the corresponding geometry as faces, edges and features. This project aims to bring these two representations together so that drawing annotations can be related to the relevant 3D model features, with supporting evidence and an indication of ambiguity.

The current implementation focuses on:

- Normalising 2D dimensions using drawing scale and dimension semantics.
- Grouping drawing entities into views and estimating each view's orientation and registration against the 3D model.
- Matching drawing circles/arcs and dimension values to 3D features and dimensions.
- Associating GD&T annotations with nearby drawing dimensions as a reviewable, provisional relationship.
- Retaining evidence, confidence values, alternative candidates and unmatched items rather than silently forcing every annotation to match.
- Producing a unified JSON representation that can be inspected in the HTML viewer.

## Repository contents

```text
Unified PMI/
├── README.md
├── unify_2d3d.py
├── ezdxf.ipynb
└── Data and Filles/
    ├── README.md
    ├── wall brackket 2D_drawing_data.json
    ├── wall bracket_3d.json
    ├── unified_wall_bracket.json
    └── Unified wall bracket.html
```

> The directory name `Data and Filles` is retained as it currently exists in the repository.

### Main files

| File | Purpose |
|---|---|
| `unify_2d3d.py` | Main 2D–3D registration, feature/dimension linking, annotation handling and unified JSON generation. |
| `ezdxf.ipynb` | Notebook for the drawing-data preparation workflow using ezdxf. |
| `wall brackket 2D_drawing_data.json` | Exported 2D drawing entities, dimensions, text and GD&T annotation data for the wall bracket. |
| `wall bracket_3d.json` | 3D model data containing part information, B-Rep faces, dimensions and recognised feature records. |
| `unified_wall_bracket.json` | Existing unified result produced by the correspondence workflow. |
| `Unified wall bracket.html` | Interactive HTML presentation of the unified wall-bracket PMI data. |

## Workflow

```text
2D engineering drawing
        │
        ▼
ezdxf-based drawing data preparation
        │
        ▼
2D JSON ──────────────────────────────┐
                                      │
3D STEP / CAD model                   │
        │                             │
        ▼                             │
3D geometry and feature data          │
        │                             │
        └──────────────┬──────────────┘
                       ▼
                unify_2d3d.py
                       │
        ┌──────────────┼────────────────┐
        ▼              ▼                ▼
  View registration  Dimension and   GD&T / title-block
  and scale handling feature linking information handling
        │              │                │
        └──────────────┼────────────────┘
                       ▼
              Unified PMI JSON
                       │
                       ▼
             HTML visualization
```

### 1. 2D drawing data

The drawing-preparation stage uses **ezdxf** to work with drawing entities and export structured information. The current pipeline expects a JSON representation containing fields such as:

- Drawing entities and their geometric attributes.
- Dimensions, including dimension type, measured value and definition points.
- Text entities used for scale and title-block interpretation.
- GD&T annotation entities.

The current input is the prepared JSON file, not a raw DXF file.

### 2. 3D model data

The unification script consumes a structured 3D JSON file. The current wall-bracket data includes:

- Part-level information such as bounding box, size and volume.
- B-Rep faces and their geometric properties.
- 3D dimensions.
- Feature records and their associated face IDs.
- Face-level GNN class information where available.

The script consumes this prepared JSON representation; it does **not** directly read a STEP file. STEP-to-JSON geometry and feature extraction is an upstream preparation stage.

### 3. 2D–3D registration and correspondence

The current `unify_2d3d.py` implementation performs the following operations:

1. Reads the drawing scale from drawing text and normalises dimension values.
2. Detects drawing views by grouping nearby geometric entities and excluding recognised title-block/frame content.
3. Tests possible 2D-view-to-3D-axis mappings, sign directions and origins.
4. Scores view registrations using geometric primitive matches, dimension support and projected bounding-box evidence.
5. Links drawing circles/arcs and dimensions to candidate 3D features or dimensions.
6. Extracts supported GD&T information and records a provisional target when a nearby diameter dimension provides a possible association.
7. Collects evidence, confidence, ambiguity and unmatched records.
8. Writes the unified result as JSON.

The matching logic uses geometric and dimensional evidence. Its confidence values are heuristic scores, **not calibrated probabilities**. GD&T target associations that rely on proximity are explicitly marked for review.

## Requirements

- Python 3.9 or newer recommended.
- Python standard library for the current `unify_2d3d.py` script.
- `ezdxf` for the drawing-data preparation notebook.

Install the drawing preparation dependency:

```bash
python -m pip install ezdxf
```

If you use a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install ezdxf
```

## Run the unification pipeline

Run the script from the `Unified PMI` directory:

```bash
python unify_2d3d.py `
  "Data and Filles/wall brackket 2D_drawing_data.json" `
  "Data and Filles/wall bracket_3d.json" `
  -o "Data and Filles/unified_wall_bracket.json"
```

The general command format is:

```bash
python unify_2d3d.py <drawing_2d.json> <brep_3d.json> -o <unified_output.json>
```

The output contains the unified part metadata, detected views and registration information, linked features, dimension links, annotations, consistency checks, summary statistics and unmatched items.

## View the wall-bracket result

### Visualization preview

The following preview illustrates the wall-bracket viewer layout: the drawing views and projected 3D feature markers are shown on the left, while the feature and dimension evidence panels are shown on the right.

[![Wall-bracket PMI visualization preview](Data%20and%20Filles/unified_wall_bracket_preview.svg)](Data%20and%20Filles/Unified%20wall%20bracket.html)

**[Open the interactive HTML visualization](Data%20and%20Filles/Unified%20wall%20bracket.html)**

The preview above is a static image for display in this README. The linked HTML file contains the interactive viewer, including selectable drawing dimensions and features, linked evidence, confidence/ambiguity information and the selection inspector. To use the interactive version, download or clone the repository and open the HTML file in a modern web browser. GitHub's normal README renderer does not execute a local HTML file as an embedded interactive application.

The existing unified data can also be inspected directly:

The existing unified data can also be inspected directly:

- [Unified JSON output](Data%20and%20Filles/unified_wall_bracket.json)
- [2D drawing JSON](Data%20and%20Filles/wall%20brackket%202D_drawing_data.json)
- [3D model JSON](Data%20and%20Filles/wall%20bracket_3d.json)

## Output and interpretation

The unified JSON includes:

- **Part metadata:** name/title, units, material information, bounding box and volume.
- **Views:** detected drawing views, projection axes, scale and registration score.
- **Features:** 3D feature identity, type, B-Rep face IDs, STEP face references, GNN face classes and linked drawing evidence.
- **Dimension links:** source drawing dimension, target 3D feature/dimension, confidence and evidence.
- **Annotations:** parsed GD&T fields, possible target and review note.
- **Checks:** drawing-scale and available weight/volume consistency checks.
- **Unmatched records:** dimensions without a supported link, skipped drawing entities, fragments and 3D features without drawing evidence.
- **Statistics:** counts of detected views, dimensions and linked 3D features.

A missing link does not necessarily mean the drawing annotation or model feature is invalid. It can mean that the current input data or matching evidence is insufficient.

## Current scope and limitations

This repository contains a wall-bracket example and a JSON-to-JSON unification pipeline. The following distinctions are important:

- The current Python entry point accepts prepared 2D and 3D JSON files; it does not perform the complete raw-DXF-to-STEP extraction process in one command.
- The quality of correspondence depends on the completeness and correctness of the input JSON, including feature definitions, face associations, dimensions and units.
- View registration is based on the geometric and dimensional evidence available in the current implementation.
- The GD&T target association described in the code is provisional when no leader/explicit target association is available; it should be checked by a user.
- Confidence scores are heuristic ranking values, not statistical probabilities or manufacturing acceptance decisions.
- The included HTML viewer presents the existing unified wall-bracket result. A live hosted viewer requires a separate web-hosting configuration such as GitHub Pages.

## Future development

Potential extensions to the current workflow include:

- Direct STEP ingestion and automated B-Rep feature extraction.
- More robust semantic recognition of manufacturing features such as holes, slots, pockets, bosses, fillets and chamfers.
- Explicit association of GD&T frames, datums, surface-finish symbols and notes with model geometry.
- Bidirectional selection between drawing annotations and corresponding 3D geometry.
- Improved handling of multiple views, section views, hidden lines and non-orthographic views.
- Validation of matching performance using labelled examples and calibrated confidence measures.
- Export of supported PMI into STEP AP242 with native PMI and geometry associations.

These are development directions, not claims that all of these capabilities are already implemented.

## Project goal

The long-term goal is a unified, traceable representation of engineering drawing PMI and 3D CAD manufacturing information, where each association can be inspected through its geometric relationship, dimensional consistency and supporting evidence.
