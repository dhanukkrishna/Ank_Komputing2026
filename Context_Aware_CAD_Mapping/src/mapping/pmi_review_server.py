
"""
Local review server for Context-Aware CAD Mapping.

Responsibilities:
- Build a unified review record for drawing annotations.
- Expose review data to the existing Three.js viewer.
- Persist manual reviewer decisions independently of pipeline outputs.
- Detect when the source drawing or STEP model has changed.
- Provide a fail-closed AP242 export endpoint until the native
  XDE/STEPCAF exporter and validator are implemented.

Run through main.py; do not run this module separately.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import webbrowser

from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


class PMIReviewServer:
    def __init__(
        self,
        project_root: Path,
        drawing_path: Path,
        step_path: Path,
        host: str = "127.0.0.1",
        port: int = 8765,
    ):
        self.project_root = Path(project_root).resolve()
        self.drawing_path = Path(drawing_path).resolve()
        self.step_path = Path(step_path).resolve()
        self.host = host
        self.port = port

        self.output_dir = self.project_root / "outputs"
        self.review_dir = self.output_dir / "review"
        self.review_file = self.review_dir / "review_decisions.json"

        self.data_paths = {
            "drawing": self.output_dir / "2d" / "2d_annotations.json",
            "geometry": self.output_dir / "3d" / "3d_geometry.json",
            "normalized": self.output_dir / "mapping" / "normalized_features.json",
            "mapping": self.output_dir / "mapping" / "final_correspondence.json",
            "confidence": self.output_dir / "mapping" / "confidence_assessment.json",
            "mesh": self.output_dir / "3d" / "face_mesh.json",
            "semantic": self.output_dir / "3d" / "semantic_features.json",
        }

        self.httpd = None

    # ---------------------------------------------------------
    # JSON and file utilities
    # ---------------------------------------------------------

    @staticmethod
    def read_json(path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"Required pipeline output is missing: {path}")

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def write_json_atomic(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(path.suffix + ".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        os.replace(temporary_path, path)

    @staticmethod
    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def source_fingerprints(self) -> dict:
        return {
            "drawing_sha256": self.sha256_file(self.drawing_path),
            "step_sha256": self.sha256_file(self.step_path),
        }

    def load_review_store(self) -> dict:
        fingerprints = self.source_fingerprints()

        if not self.review_file.exists():
            return {
                "schema_version": "1.0",
                "source_fingerprints": fingerprints,
                "decisions": {},
            }

        store = self.read_json(self.review_file)

        old_fingerprints = store.get("source_fingerprints", {})
        store["source_changed"] = old_fingerprints != fingerprints

        # Preserve old decisions, but do not silently apply them to a
        # different drawing or STEP model.
        if store["source_changed"]:
            store["stale_decisions"] = True
        else:
            store["stale_decisions"] = False

        return store

    # ---------------------------------------------------------
    # Build unified annotation-level review records
    # ---------------------------------------------------------

    def build_review_data(self) -> dict:
        drawing = self.read_json(self.data_paths["drawing"])
        geometry = self.read_json(self.data_paths["geometry"])
        normalized = self.read_json(self.data_paths["normalized"])
        mapping = self.read_json(self.data_paths["mapping"])
        confidence = self.read_json(self.data_paths["confidence"])
        mesh = self.read_json(self.data_paths["mesh"])

        normalized_drawing = normalized.get("drawing_2d", {})
        normalized_features = normalized_drawing.get("features", [])
        normalized_dimensions = normalized_drawing.get("dimensions", [])

        correspondence_records = mapping.get("correspondences", [])
        confidence_records = (
            confidence.get("assessments")
            or confidence.get("feature_assessments")
            or confidence.get("results")
            or []
        )

        feature_by_source_annotation = {
            item.get("source_annotation_id"): item
            for item in normalized_features
            if item.get("source_annotation_id")
        }

        feature_by_id = {
            item.get("feature_id"): item
            for item in normalized_features
            if item.get("feature_id")
        }

        dimension_by_id = {
            item.get("dimension_id"): item
            for item in normalized_dimensions
            if item.get("dimension_id")
        }

        correspondence_by_feature = {
            item.get("drawing_feature_id"): item
            for item in correspondence_records
            if item.get("drawing_feature_id")
        }

        confidence_by_feature = {
            item.get("drawing_feature_id") or item.get("feature_id"): item
            for item in confidence_records
        }

        valid_face_ids = {
            int(item["face_id"])
            for item in geometry.get("faces", [])
            if item.get("face_id") is not None
        }

        valid_face_ids.intersection_update(
            int(item["face_id"])
            for item in mesh.get("faces", [])
            if item.get("face_id") is not None
        )

        def candidates_for_feature(feature_id):
            correspondence = correspondence_by_feature.get(feature_id, {})
            candidates = []

            for candidate in correspondence.get("candidates", []):
                face_ids = sorted({
                    int(face_id)
                    for face_id in candidate.get("source_face_ids", [])
                    if str(face_id).isdigit()
                    and int(face_id) in valid_face_ids
                })

                candidates.append({
                    "cad_feature_id": candidate.get("cad_feature_id"),
                    "cad_feature_type": candidate.get("cad_feature_type"),
                    "rank": candidate.get("rank"),
                    "heuristic_score": candidate.get("context_score"),
                    "score_type": candidate.get(
                        "score_type", "heuristic_not_probability"
                    ),
                    "face_ids": face_ids,
                    "evidence": candidate.get("evidence", {}),
                })

            return {
                "feature_id": feature_id,
                "decision": correspondence.get("decision", "unmatched"),
                "status": correspondence.get("status", "unmatched"),
                "candidate_count": len(candidates),
                "candidates": candidates,
                "confidence_assessment": confidence_by_feature.get(
                    feature_id, {}
                ),
            }

        records = []

        def add_record(
            annotation,
            category,
            annotation_id,
            linked_feature_ids=None,
            normalized_id=None,
        ):
            if not annotation_id:
                return

            linked_feature_ids = linked_feature_ids or []

            linked_features = [
                candidates_for_feature(feature_id)
                for feature_id in linked_feature_ids
                if feature_id in feature_by_id
            ]

            all_candidate_faces = sorted({
                face_id
                for linked in linked_features
                for candidate in linked["candidates"]
                for face_id in candidate["face_ids"]
            })

            records.append({
                "annotation_id": annotation_id,
                "normalized_id": normalized_id,
                "category": category,
                "annotation_type": annotation.get("type", category),
                "value": (
                    annotation.get("value")
                    or annotation.get("text")
                    or annotation.get("symbol")
                    or annotation.get("description")
                    or ""
                ),
                "description": annotation.get("description", ""),
                "view": annotation.get("view", ""),
                "recognition_confidence": annotation.get(
                    "confidence",
                    annotation.get("recognition_confidence"),
                ),
                "localization_confidence": annotation.get(
                    "localization_confidence"
                ),
                "bounding_box": annotation.get("bounding_box"),
                "linked_feature_ids": linked_feature_ids,
                "feature_candidates": linked_features,
                "candidate_face_ids": all_candidate_faces,
                "review": {
                    "status": "unreviewed",
                    "selected_cad_feature_ids": [],
                    "selected_face_ids": [],
                    "reviewer_note": "",
                },
            })

        # Geometric features
        for annotation in drawing.get("geometric_features", []):
            annotation_id = annotation.get("annotation_id")
            normalized_feature = feature_by_source_annotation.get(annotation_id)
            feature_ids = (
                [normalized_feature["feature_id"]]
                if normalized_feature
                else []
            )

            add_record(
                annotation,
                "geometric_feature",
                annotation_id,
                feature_ids,
                normalized_feature.get("feature_id")
                if normalized_feature else None,
            )

        # Dimensions
        for annotation in drawing.get("dimensions", []):
            annotation_id = annotation.get("annotation_id")
            suffix = (
                annotation_id.replace("DIM_", "")
                if annotation_id else ""
            )
            normalized_id = f"2D_DIM_{suffix}" if suffix else None
            normalized_dimension = dimension_by_id.get(normalized_id, {})

            linked_feature_ids = normalized_dimension.get(
                "associated_feature_ids", []
            )

            add_record(
                annotation,
                "dimension",
                annotation_id,
                linked_feature_ids,
                normalized_id,
            )

        # GD&T
        for annotation in (
            drawing.get("gdt_annotations")
            or drawing.get("gd_t_annotations")
            or []
        ):
            add_record(
                annotation,
                "gdt",
                annotation.get("annotation_id"),
            )

        # Manufacturing notes
        for annotation in drawing.get("manufacturing_notes", []):
            if isinstance(annotation, str):
                annotation = {"value": annotation}

            add_record(
                annotation,
                "manufacturing_note",
                annotation.get("annotation_id"),
            )

        # Other text annotations
        for annotation in drawing.get("text_annotations", []):
            add_record(
                annotation,
                "text",
                annotation.get("annotation_id"),
            )

        # Drawing views are retained as context, not treated as PMI.
        views = drawing.get("views", [])

        store = self.load_review_store()
        decisions = store.get("decisions", {})

        for record in records:
            saved = decisions.get(record["annotation_id"])

            if saved and not store.get("stale_decisions", False):
                record["review"] = saved

            elif saved:
                record["review"]["status"] = "stale"

        return {
            "schema_version": "1.0",
            "project": "Context-Aware CAD Mapping",
            "source_fingerprints": self.source_fingerprints(),
            "source_changed": store.get("source_changed", False),
            "stale_decisions": store.get("stale_decisions", False),
            "drawing_metadata": drawing.get("drawing_metadata", {}),
            "views": views,
            "model_metadata": geometry.get("model_metadata", {}),
            "unit_compatibility": normalized.get("unit_compatibility", {}),
            "face_count": len(valid_face_ids),
            "annotations": records,
            "review_summary": {
                "total_annotations": len(records),
                "reviewed": sum(
                    1 for item in records
                    if item["review"]["status"] in ("confirmed", "rejected")
                ),
                "unreviewed": sum(
                    1 for item in records
                    if item["review"]["status"] == "unreviewed"
                ),
            },
        }

    # ---------------------------------------------------------
    # Save reviewer decisions
    # ---------------------------------------------------------

    def save_decision(self, payload: dict) -> dict:
        annotation_id = payload.get("annotation_id")
        status = payload.get("status")

        if not annotation_id:
            raise ValueError("annotation_id is required.")

        allowed_statuses = {"confirmed", "rejected", "unreviewed"}

        if status not in allowed_statuses:
            raise ValueError(
                f"status must be one of: {sorted(allowed_statuses)}"
            )

        review_data = self.build_review_data()
        annotation_ids = {
            item["annotation_id"]
            for item in review_data["annotations"]
        }

        if annotation_id not in annotation_ids:
            raise ValueError(f"Unknown annotation ID: {annotation_id}")

        selected_feature_ids = payload.get(
            "selected_cad_feature_ids", []
        )
        selected_face_ids = payload.get("selected_face_ids", [])

        if not isinstance(selected_feature_ids, list):
            raise ValueError("selected_cad_feature_ids must be a list.")

        if not isinstance(selected_face_ids, list):
            raise ValueError("selected_face_ids must be a list.")

        valid_faces = set()
        valid_features = set()

        for record in review_data["annotations"]:
            if record["annotation_id"] != annotation_id:
                continue

            for linked in record["feature_candidates"]:
                for candidate in linked["candidates"]:
                    valid_features.add(candidate["cad_feature_id"])
                    valid_faces.update(candidate["face_ids"])

        # A reviewer may manually select any existing B-Rep face,
        # even if the automatic candidate generator did not propose it.
        geometry = self.read_json(self.data_paths["geometry"])
        valid_faces.update(
            int(face["face_id"])
            for face in geometry.get("faces", [])
            if face.get("face_id") is not None
        )

        unknown_features = set(selected_feature_ids) - valid_features
        if unknown_features:
            raise ValueError(
                "Unknown CAD candidate feature IDs: "
                + ", ".join(sorted(unknown_features))
            )

        normalized_face_ids = []
        for face_id in selected_face_ids:
            try:
                normalized_face_ids.append(int(face_id))
            except (TypeError, ValueError):
                raise ValueError(f"Invalid face ID: {face_id}")

        unknown_faces = set(normalized_face_ids) - valid_faces
        if unknown_faces:
            raise ValueError(
                "Unknown STEP face IDs: "
                + ", ".join(map(str, sorted(unknown_faces)))
            )

        if status == "confirmed" and not (
            selected_feature_ids or normalized_face_ids
        ):
            raise ValueError(
                "A confirmed decision must select at least one CAD feature or face."
            )

        store = self.load_review_store()

        if store.get("stale_decisions"):
            raise ValueError(
                "Saved decisions belong to a different source drawing or STEP model. "
                "Review them before saving new decisions."
            )

        decision = {
            "status": status,
            "selected_cad_feature_ids": sorted(set(selected_feature_ids)),
            "selected_face_ids": sorted(set(normalized_face_ids)),
            "reviewer_note": str(payload.get("reviewer_note", ""))[:4000],
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        store["schema_version"] = "1.0"
        store["source_fingerprints"] = self.source_fingerprints()
        store.setdefault("decisions", {})
        store["decisions"][annotation_id] = decision
        store.pop("source_changed", None)
        store["stale_decisions"] = False

        self.write_json_atomic(self.review_file, store)

        return {
            "saved": True,
            "annotation_id": annotation_id,
            "decision": decision,
            "review_file": str(self.review_file),
        }

    # ---------------------------------------------------------
    # HTTP server
    # ---------------------------------------------------------

    def handler_class(self):
        server_instance = self

        class ReviewHandler(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(
                    *args,
                    directory=str(server_instance.project_root),
                    **kwargs,
                )

            def log_message(self, format_string, *args):
                print("[REVIEW SERVER]", format_string % args)

            def send_json(self, status_code: int, data: dict):
                body = json.dumps(
                    data,
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")

                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1")
                self.end_headers()
                self.wfile.write(body)

            def read_request_json(self):
                length = int(self.headers.get("Content-Length", "0"))

                if length <= 0 or length > 2_000_000:
                    raise ValueError("Invalid request body size.")

                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_GET(self):
                path = urlparse(self.path).path

                if path == "/api/review-data":
                    try:
                        self.send_json(200, server_instance.build_review_data())
                    except Exception as error:
                        self.send_json(500, {
                            "error": str(error),
                            "type": type(error).__name__,
                        })
                    return

                if path == "/api/health":
                    self.send_json(200, {
                        "status": "ok",
                        "service": "PMI review server",
                    })
                    return

                if path == "/":
                    self.path = "/visualization/index.html"

                super().do_GET()

            def do_POST(self):
                path = urlparse(self.path).path

                try:
                    payload = self.read_request_json()

                    if path == "/api/review-decision":
                        result = server_instance.save_decision(payload)
                        self.send_json(200, result)
                        return

                    if path == "/api/export-ap242":
                        self.send_json(501, {
                            "status": "not_implemented",
                            "native_pmi_exported": False,
                            "message": (
                                "The review backend is ready, but native AP242 "
                                "authoring is not connected yet. No STEP file was "
                                "created. The XDE/STEPCAF exporter and re-import "
                                "validator must be implemented before export is enabled."
                            ),
                        })
                        return

                    self.send_json(404, {"error": "Unknown API endpoint."})

                except ValueError as error:
                    self.send_json(400, {"error": str(error)})

                except Exception as error:
                    self.send_json(500, {
                        "error": str(error),
                        "type": type(error).__name__,
                    })

        return ReviewHandler

    def serve_forever(self):
        handler = self.handler_class()

        self.httpd = ThreadingHTTPServer(
            (self.host, self.port),
            handler,
        )

        url = f"http://{self.host}:{self.port}/"

        print("\n" + "=" * 70)
        print("INTERACTIVE PMI REVIEW SERVER")
        print("=" * 70)
        print("Viewer URL:", url)
        print("Review decisions:", self.review_file)
        print("Press CTRL+C in this terminal to stop the server.")

        threading.Timer(
            1.0,
            lambda: webbrowser.open(url),
        ).start()

        try:
            self.httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping PMI review server...")
        finally:
            self.httpd.server_close()
