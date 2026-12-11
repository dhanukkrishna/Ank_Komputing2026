
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  CSS2DRenderer,
  CSS2DObject
} from "three/addons/renderers/CSS2DRenderer.js";

/*
 * Context-Aware CAD Mapping
 * Interactive 3D STEP PMI review viewer.
 *
 * API:
 *   GET  /api/review-data
 *   POST /api/review-decision
 *
 * Data:
 *   /outputs/3d/face_mesh.json
 *   /outputs/3d/3d_geometry.json
 *
 * Candidate associations are suggestions, not confirmed matches.
 */

const $ = id => document.getElementById(id);
const asArray = value => Array.isArray(value) ? value : [];

const state = {
  reviewData: null,
  annotations: [],
  meshData: null,
  geometryData: null,

  scene: null,
  camera: null,
  renderer: null,
  labelRenderer: null,
  controls: null,

  modelGroup: null,
  calloutGroup: null,

  faceMeshes: new Map(),
  faceAnchors: new Map(),
  raycastMeshes: [],

  selectedAnnotationId: null,
  selectedFaceId: null,
  hoveredFaceId: null,

  draftFeatureIds: new Set(),
  draftFaceIds: new Set(),
  reviewerNote: "",

  filter: "all",
  wireframe: false,
  labelsVisible: true,
  saving: false,

  modelCenter: new THREE.Vector3(),
  modelRadius: 1
};


/* =========================================================
   GENERAL HELPERS
========================================================= */

function html(value) {
  return String(value ?? "").replace(/[&<>"']/g, char => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  })[char]);
}

function textValue(value) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }

  if (typeof value === "object") {
    return html(JSON.stringify(value));
  }

  return html(value);
}

function annotationLabel(item) {
  return item.value ||
    item.description ||
    item.annotation_type ||
    item.annotation_id ||
    "PMI annotation";
}

function selectedAnnotation() {
  return state.annotations.find(
    item => item.annotation_id === state.selectedAnnotationId
  ) || null;
}

function reviewOf(item) {
  return item?.review || {
    status: "unreviewed",
    selected_cad_feature_ids: [],
    selected_face_ids: [],
    reviewer_note: ""
  };
}

function reviewStatus(item) {
  return reviewOf(item).status || "unreviewed";
}

function candidateRecords(item) {
  return asArray(item?.feature_candidates).flatMap(link =>
    asArray(link.candidates).map(candidate => ({
      ...candidate,
      drawing_feature_id: link.feature_id
    }))
  );
}

function candidateFaceIds(item) {
  return [...new Set(
    candidateRecords(item).flatMap(candidate =>
      asArray(candidate.face_ids)
        .map(Number)
        .filter(Number.isFinite)
    )
  )];
}

function savedFaceIds(item) {
  return asArray(reviewOf(item).selected_face_ids)
    .map(Number)
    .filter(Number.isFinite);
}

function annotationFaceIds(item) {
  const draft = item?.annotation_id === state.selectedAnnotationId
    ? [...state.draftFaceIds]
    : [];

  return [...new Set([
    ...candidateFaceIds(item),
    ...savedFaceIds(item),
    ...draft
  ])];
}

function confidenceLabel(value) {
  if (value === null || value === undefined || value === "") {
    return "Not available";
  }

  if (typeof value === "number") {
    return value <= 1
      ? `${(value * 100).toFixed(1)}%`
      : value.toFixed(1);
  }

  return textValue(value);
}

async function getJSON(url) {
  const response = await fetch(url, { cache: "no-store" });

  if (!response.ok) {
    throw new Error(`${url} returned HTTP ${response.status}`);
  }

  return response.json();
}

async function postJSON(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  const result = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      result.error || result.message || `HTTP ${response.status}`
    );
  }

  return result;
}


/* =========================================================
   LOAD PROJECT DATA
========================================================= */

async function main() {
  try {
    setLoading("Loading review data and STEP geometry…");

    const [reviewData, meshData, geometryData] = await Promise.all([
      getJSON("/api/review-data"),
      getJSON("/outputs/3d/face_mesh.json"),
      getJSON("/outputs/3d/3d_geometry.json")
    ]);

    if (!Array.isArray(reviewData.annotations)) {
      throw new Error(
        "The review API response does not contain an annotations array."
      );
    }

    if (!Array.isArray(meshData.faces) || meshData.faces.length === 0) {
      throw new Error(
        "face_mesh.json does not contain any STEP face meshes."
      );
    }

    if (!Array.isArray(geometryData.faces)) {
      throw new Error(
        "3d_geometry.json does not contain a faces array."
      );
    }

    state.reviewData = reviewData;
    state.annotations = reviewData.annotations;
    state.meshData = meshData;
    state.geometryData = geometryData;

    initializeScene();
    buildModel();
    bindControls();

    renderAnnotationList();
    renderSummary();
    renderEmptyInspector();

    updateFaceColors();
    rebuildCallouts();

    $("loading").style.display = "none";

    $("headerStatus").textContent =
      `${state.annotations.length} annotations · ` +
      `${state.faceMeshes.size} STEP faces`;

    console.info("PMI viewer initialized", {
      annotationCount: state.annotations.length,
      meshFaceCount: state.faceMeshes.size,
      geometryFaceCount: geometryData.faces.length,
      staleDecisions: Boolean(reviewData.stale_decisions)
    });

  } catch (error) {
    console.error("PMI viewer initialization failed:", error);

    $("loading").classList.add("error");
    $("loading").textContent =
      "VIEWER INITIALIZATION FAILED\n\n" +
      (error.stack || error.message);

    $("headerStatus").textContent = "Viewer initialization failed";
  }
}

function setLoading(message) {
  $("loading").style.display = "flex";
  $("loading").textContent = message;
}


/* =========================================================
   THREE.JS SCENE
========================================================= */

function initializeScene() {
  const viewport = $("viewport");

  state.scene = new THREE.Scene();
  state.scene.background = new THREE.Color(0x182331);

  state.camera = new THREE.PerspectiveCamera(
    42,
    1,
    0.001,
    100000
  );

  state.renderer = new THREE.WebGLRenderer({
    canvas: $("viewer"),
    antialias: true,
    alpha: false
  });

  state.renderer.setPixelRatio(
    Math.min(window.devicePixelRatio || 1, 2)
  );

  state.scene.add(
    new THREE.HemisphereLight(0xffffff, 0x718096, 2.0)
  );

  const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
  keyLight.position.set(6, 8, 10);
  state.scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xffffff, 0.9);
  fillLight.position.set(-7, -4, -6);
  state.scene.add(fillLight);

  state.modelGroup = new THREE.Group();
  state.calloutGroup = new THREE.Group();

  state.scene.add(state.modelGroup);
  state.scene.add(state.calloutGroup);

  state.controls = new OrbitControls(
    state.camera,
    state.renderer.domElement
  );

  state.controls.enableDamping = true;
  state.controls.dampingFactor = 0.07;
  state.controls.screenSpacePanning = true;

  state.labelRenderer = new CSS2DRenderer();
  state.labelRenderer.setSize(
    viewport.clientWidth,
    viewport.clientHeight
  );

  state.labelRenderer.domElement.style.position = "absolute";
  state.labelRenderer.domElement.style.inset = "0";
  state.labelRenderer.domElement.style.pointerEvents = "none";

  $("labelRenderer").appendChild(
    state.labelRenderer.domElement
  );

  new ResizeObserver(resizeViewer).observe(viewport);

  bindFacePicking();

  function animate() {
    requestAnimationFrame(animate);

    state.controls.update();

    state.renderer.render(
      state.scene,
      state.camera
    );

    state.labelRenderer.render(
      state.scene,
      state.camera
    );
  }

  animate();
}


/* =========================================================
   BUILD THE STEP MODEL FROM FACE MESHES
========================================================= */

function buildModel() {
  const baseColor = 0x9ba8b5;

  for (const face of state.meshData.faces) {
    const faceId = Number(face.face_id);

    if (!Number.isFinite(faceId)) {
      console.warn("Skipping mesh with invalid face_id", face);
      continue;
    }

    if (!Array.isArray(face.vertices) ||
        !Array.isArray(face.triangles)) {
      console.warn("Skipping malformed mesh face", faceId);
      continue;
    }

    const positions = face.vertices.flat().map(Number);
    const indices = face.triangles.flat().map(Number);

    if (!positions.length || !indices.length) {
      console.warn("Skipping empty mesh face", faceId);
      continue;
    }

    if (positions.some(value => !Number.isFinite(value)) ||
        indices.some(value => !Number.isInteger(value))) {
      console.warn("Skipping invalid vertex/index data", faceId);
      continue;
    }

    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3)
    );

    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();

    const material = new THREE.MeshStandardMaterial({
      color: baseColor,
      roughness: 0.62,
      metalness: 0.06,
      side: THREE.DoubleSide,
      wireframe: false
    });

    const mesh = new THREE.Mesh(geometry, material);

    mesh.userData.faceId = faceId;

    state.modelGroup.add(mesh);
    state.faceMeshes.set(faceId, mesh);
    state.raycastMeshes.push(mesh);

    // Use the actual mesh bounding-box center as a stable
    // anchor. This avoids depending on a centroid field
    // that may not exist in geometry JSON.
    const center = new THREE.Vector3();

    geometry.boundingBox.getCenter(center);

    state.faceAnchors.set(faceId, center);
  }

  if (!state.raycastMeshes.length) {
    throw new Error(
      "No valid face meshes could be built from face_mesh.json."
    );
  }

  const bounds = new THREE.Box3().setFromObject(state.modelGroup);

  bounds.getCenter(state.modelCenter);

  const size = bounds.getSize(new THREE.Vector3());

  state.modelRadius = Math.max(size.length() / 2, 0.001);

  // Center the STEP model around the scene origin.
  state.modelGroup.position.copy(
    state.modelCenter.clone().multiplyScalar(-1)
  );

  fitCamera();

  console.info("STEP model built", {
    faces: state.faceMeshes.size,
    dimensions: size.toArray()
  });
}


/* =========================================================
   CAMERA AND RESIZE
========================================================= */

function fitCamera() {
  if (!state.camera || !state.controls) return;

  const viewport = $("viewport");
  const width = Math.max(viewport.clientWidth, 1);
  const height = Math.max(viewport.clientHeight, 1);

  const verticalFov = THREE.MathUtils.degToRad(
    state.camera.fov
  );

  const horizontalFov = 2 * Math.atan(
    Math.tan(verticalFov / 2) * width / height
  );

  const limitingFov = Math.min(verticalFov, horizontalFov);

  const distance =
    state.modelRadius / Math.sin(limitingFov / 2) * 1.6;

  state.camera.position.set(
    distance * 1.6,
    distance * 1.2,
    distance * 1.7
  );

  state.camera.up.set(0, 1, 0);
  state.camera.near = Math.max(state.modelRadius / 1000, 0.0001);
  state.camera.far = Math.max(state.modelRadius * 1000, 1000);
  state.camera.updateProjectionMatrix();

  state.controls.target.set(0, 0, 0);
  state.controls.update();
}

function resizeViewer() {
  if (!state.camera || !state.renderer) return;

  const viewport = $("viewport");
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;

  if (!width || !height) return;

  state.camera.aspect = width / height;
  state.camera.updateProjectionMatrix();

  state.renderer.setSize(width, height, false);
  state.labelRenderer.setSize(width, height);
}


/* =========================================================
   FACE ANCHORS AND PMI CALLOUTS
========================================================= */

function faceAnchorInScene(faceId) {
  const localAnchor = state.faceAnchors.get(Number(faceId));

  if (!localAnchor) return null;

  return localAnchor.clone().add(state.modelGroup.position);
}

function annotationAnchor(item) {
  const faceIds = annotationFaceIds(item);

  const points = faceIds
    .map(faceAnchorInScene)
    .filter(Boolean);

  if (!points.length) return null;

  const center = new THREE.Vector3();

  points.forEach(point => center.add(point));

  return center.divideScalar(points.length);
}

function calloutColor(item) {
  if (item.annotation_id === state.selectedAnnotationId) {
    return 0xffd166;
  }

  if (reviewStatus(item) === "confirmed") {
    return 0x55d6a0;
  }

  return 0xf4a261;
}

function clearCallouts() {
  while (state.calloutGroup.children.length) {
    const object = state.calloutGroup.children[0];

    state.calloutGroup.remove(object);

    if (object.geometry) object.geometry.dispose();

    if (object.material) {
      if (Array.isArray(object.material)) {
        object.material.forEach(material => material.dispose());
      } else {
        object.material.dispose();
      }
    }

    if (object.element?.remove) {
      object.element.remove();
    }
  }
}

function rebuildCallouts() {
  clearCallouts();

  if (!state.labelsVisible) return;

  const items = state.annotations.filter(item => {
    // Only place a 3D callout when there is at least one
    // candidate, saved, or current draft face association.
    return annotationAnchor(item) !== null;
  });

  items.forEach((item, index) => {
    const anchor = annotationAnchor(item);

    if (!anchor) return;

    // Distribute labels around the model to reduce overlap.
    const angle = index * 2.399963229728653;

    const direction = new THREE.Vector3(
      Math.cos(angle),
      0.55 + (index % 3) * 0.18,
      Math.sin(angle)
    ).normalize();

    const labelPosition = anchor.clone().add(
      direction.multiplyScalar(
        state.modelRadius * (0.28 + (index % 4) * 0.06)
      )
    );

    const color = calloutColor(item);

    const lineGeometry = new THREE.BufferGeometry().setFromPoints([
      anchor,
      labelPosition
    ]);

    const lineMaterial = new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity: 0.95
    });

    state.calloutGroup.add(
      new THREE.Line(lineGeometry, lineMaterial)
    );

    const element = document.createElement("button");

    element.type = "button";
    element.className = "pmi-label";

    if (item.annotation_id === state.selectedAnnotationId) {
      element.classList.add("selected");
    }

    if (reviewStatus(item) === "confirmed") {
      element.classList.add("confirmed");
    }

    const label = annotationLabel(item);
    const shortLabel = label.length > 58
      ? `${label.slice(0, 55)}…`
      : label;

    element.innerHTML = `
      ${html(shortLabel)}
      <span class="label-id">
        ${html(item.annotation_id)} · ${html(reviewStatus(item))}
      </span>
    `;

    element.title = `${item.annotation_id}: ${label}`;

    element.addEventListener("click", event => {
      event.stopPropagation();
      selectAnnotation(item.annotation_id);
    });

    const cssLabel = new CSS2DObject(element);

    cssLabel.position.copy(labelPosition);

    state.calloutGroup.add(cssLabel);
  });
}


/* =========================================================
   FACE COLORING
========================================================= */

function updateFaceColors() {
  const item = selectedAnnotation();

  const candidateFaces = new Set(candidateFaceIds(item));
  const savedFaces = new Set(savedFaceIds(item));

  for (const [faceId, mesh] of state.faceMeshes) {
    let color = 0x9ba8b5;

    if (candidateFaces.has(faceId)) {
      color = 0xf4a261;
    }

    if (savedFaces.has(faceId)) {
      color = 0x55d6a0;
    }

    if (item && state.draftFaceIds.has(faceId)) {
      color = 0x55d6a0;
    }

    if (faceId === state.hoveredFaceId) {
      color = 0x36c6e8;
    }

    if (faceId === state.selectedFaceId) {
      color = 0xffd166;
    }

    mesh.material.color.setHex(color);
    mesh.material.wireframe = state.wireframe;
  }
}


/* =========================================================
   3D FACE PICKING
========================================================= */

function bindFacePicking() {
  const canvas = $("viewer");

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  let pointerDown = null;

  function faceAtPointer(event) {
    const rect = canvas.getBoundingClientRect();

    pointer.x =
      ((event.clientX - rect.left) / rect.width) * 2 - 1;

    pointer.y =
      -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointer, state.camera);

    const hits = raycaster.intersectObjects(
      state.raycastMeshes,
      false
    );

    return hits.length
      ? Number(hits[0].object.userData.faceId)
      : null;
  }

  canvas.addEventListener("pointerdown", event => {
    pointerDown = {
      x: event.clientX,
      y: event.clientY,
      button: event.button
    };
  });

  canvas.addEventListener("pointerup", event => {
    if (!pointerDown) return;

    const moved = Math.hypot(
      event.clientX - pointerDown.x,
      event.clientY - pointerDown.y
    ) > 5;

    const validButton = pointerDown.button === 0 &&
      event.button === 0;

    pointerDown = null;

    // Ignore orbit/pan gestures.
    if (moved || !validButton) return;

    const faceId = faceAtPointer(event);

    if (faceId !== null) {
      selectFace(faceId);
    }
  });

  canvas.addEventListener("pointermove", event => {
    if (pointerDown) return;

    const faceId = faceAtPointer(event);

    if (faceId !== state.hoveredFaceId) {
      state.hoveredFaceId = faceId;
      updateFaceColors();
    }

    canvas.style.cursor =
      faceId === null ? "default" : "pointer";
  });

  canvas.addEventListener("pointerleave", () => {
    state.hoveredFaceId = null;
    updateFaceColors();
  });
}

function selectFace(faceId) {
  state.selectedFaceId = Number(faceId);

  const item = selectedAnnotation();

  if (item) {
    if (state.draftFaceIds.has(faceId)) {
      state.draftFaceIds.delete(faceId);
    } else {
      state.draftFaceIds.add(faceId);
    }

    renderInspector(item);
    rebuildCallouts();
  } else {
    renderFaceInspector(faceId);
  }

  updateFaceColors();
}


/* =========================================================
   ANNOTATION LIST AND FILTERS
========================================================= */

function renderAnnotationList() {
  const list = $("annotationList");

  const visible = state.annotations.filter(item =>
    state.filter === "all" || item.category === state.filter
  );

  if (!visible.length) {
    list.innerHTML =
      `<div class="empty">No annotations in this category.</div>`;
    return;
  }

  list.innerHTML = visible.map(item => {
    const active =
      item.annotation_id === state.selectedAnnotationId;

    const faceCount = candidateFaceIds(item).length;

    return `
      <button
        type="button"
        class="annotation-item ${active ? "active" : ""}"
        data-annotation="${html(item.annotation_id)}"
      >
        <div class="annotation-main">
          ${html(item.annotation_id)} · ${html(item.category)}
        </div>

        <div class="annotation-value">
          ${html(annotationLabel(item))}
        </div>

        <span class="status ${html(reviewStatus(item))}">
          ${html(reviewStatus(item))}
        </span>

        <div class="annotation-meta">
          ${faceCount} candidate faces
          ${item.view ? ` · ${html(item.view)}` : ""}
        </div>
      </button>
    `;
  }).join("");

  list.querySelectorAll("[data-annotation]").forEach(button => {
    button.addEventListener("click", () => {
      selectAnnotation(button.dataset.annotation);
    });
  });
}

function renderSummary() {
  const total = state.annotations.length;

  const confirmed = state.annotations.filter(
    item => reviewStatus(item) === "confirmed"
  ).length;

  const rejected = state.annotations.filter(
    item => reviewStatus(item) === "rejected"
  ).length;

  const withCandidates = state.annotations.filter(
    item => candidateFaceIds(item).length > 0
  ).length;

  $("reviewSummary").innerHTML = `
    <span class="pill">${total} annotations</span>
    <span class="pill">${withCandidates} with face candidates</span>
    <span class="pill">${confirmed} confirmed</span>
    <span class="pill">${rejected} rejected</span>
  `;
}

function bindControls() {
  $("filters").querySelectorAll("[data-filter]").forEach(button => {
    button.addEventListener("click", () => {
      state.filter = button.dataset.filter;

      $("filters").querySelectorAll(".filter").forEach(filterButton => {
        filterButton.classList.toggle(
          "active",
          filterButton === button
        );
      });

      renderAnnotationList();
    });
  });

  $("resetView").addEventListener("click", fitCamera);

  $("toggleWireframe").addEventListener("click", () => {
    state.wireframe = !state.wireframe;

    $("toggleWireframe").textContent =
      state.wireframe ? "Solid view" : "Wireframe";

    updateFaceColors();
  });

  $("toggleLabels").addEventListener("click", () => {
    state.labelsVisible = !state.labelsVisible;

    $("toggleLabels").textContent =
      state.labelsVisible ? "Hide labels" : "Show labels";

    rebuildCallouts();
  });

  $("clearSelection").addEventListener("click", clearSelection);
}


/* =========================================================
   SELECT A DRAWING ANNOTATION
========================================================= */

function selectAnnotation(annotationId) {
  const item = state.annotations.find(
    record => record.annotation_id === annotationId
  );

  if (!item) return;

  state.selectedAnnotationId = annotationId;
  state.selectedFaceId = null;

  const saved = reviewOf(item);

  state.draftFeatureIds = new Set(
    asArray(saved.selected_cad_feature_ids)
  );

  state.draftFaceIds = new Set(
    savedFaceIds(item)
  );

  state.reviewerNote = saved.reviewer_note || "";

  renderAnnotationList();
  renderInspector(item);
  renderSummary();

  updateFaceColors();
  rebuildCallouts();

  $("headerStatus").textContent =
    `${annotationId} · ${item.category} · ${reviewStatus(item)}`;
}


/* =========================================================
   REVIEW INSPECTOR
========================================================= */

function renderEmptyInspector() {
  $("inspector").innerHTML = `
    <div class="empty">
      Select an annotation to inspect its STEP face candidates.
      Click a face on the 3D model to add or remove it from
      the draft association.
    </div>
  `;
}

function renderInspector(item) {
  const candidates = candidateRecords(item);
  const faces = candidateFaceIds(item);
  const stale = Boolean(state.reviewData?.stale_decisions);

  const featureHTML = candidates.length
    ? candidates.map(candidate => {
        const id = candidate.cad_feature_id;
        const checked = state.draftFeatureIds.has(id);

        return `
          <label class="detail-row">
            <span>
              <input
                type="checkbox"
                data-feature="${html(id)}"
                ${checked ? "checked" : ""}
              >
              ${html(id)}
            </span>
            <span>${html(candidate.cad_feature_type)}</span>
          </label>
        `;
      }).join("")
    : `<div class="empty">No automatic CAD feature candidates.</div>`;

  const faceHTML = faces.length
    ? faces.map(id => `
        <button
          type="button"
          class="face-chip ${state.draftFaceIds.has(id) ? "selected" : ""}"
          data-face="${id}"
        >Face ${id}</button>
      `).join("")
    : `<div class="empty">
        No automatic face candidates. You can select faces directly
        on the 3D model.
      </div>`;

  $("inspector").innerHTML = `
    <div class="detail-row">
      <span>Annotation</span>
      <span>${html(item.annotation_id)}</span>
    </div>

    <div class="detail-row">
      <span>Category</span>
      <span>${html(item.category)}</span>
    </div>

    <div class="detail-row">
      <span>Value</span>
      <span>${html(annotationLabel(item))}</span>
    </div>

    <div class="detail-row">
      <span>View</span>
      <span>${textValue(item.view)}</span>
    </div>

    <div class="detail-row">
      <span>Recognition confidence</span>
      <span>${confidenceLabel(item.recognition_confidence)}</span>
    </div>

    <div class="detail-row">
      <span>Review status</span>
      <span>${html(reviewStatus(item))}</span>
    </div>

    <div class="panel-heading">CAD feature candidates</div>
    <div id="featureChoices">${featureHTML}</div>

    <div class="panel-heading">Candidate STEP faces</div>
    <div>${faceHTML}</div>

    <div class="detail-row">
      <span>Draft features</span>
      <span>${state.draftFeatureIds.size}</span>
    </div>

    <div class="detail-row">
      <span>Draft faces</span>
      <span>${[...state.draftFaceIds].join(", ") || "None"}</span>
    </div>

    <div class="panel-heading">Reviewer note</div>

    <textarea
      id="reviewerNote"
      maxlength="4000"
      placeholder="Record why this geometry is associated..."
    >${html(state.reviewerNote)}</textarea>

    <div class="actions">
      <button
        class="action confirm"
        id="confirmReview"
        ${stale ? "disabled" : ""}
      >Confirm</button>

      <button
        class="action reject"
        id="rejectReview"
        ${stale ? "disabled" : ""}
      >Reject</button>

      <button
        class="action"
        id="clearDraft"
        ${stale ? "disabled" : ""}
      >Clear draft</button>
    </div>

    <div class="empty" id="saveMessage">
      ${stale
        ? "The source drawing or STEP file changed. Existing review decisions are stale."
        : "Orange faces are candidates. Green faces are saved or currently selected. Confirm only after checking the model."}
    </div>
  `;

  $("featureChoices").querySelectorAll("[data-feature]").forEach(input => {
    input.addEventListener("change", () => {
      const id = input.dataset.feature;

      if (input.checked) {
        state.draftFeatureIds.add(id);
      } else {
        state.draftFeatureIds.delete(id);
      }

      updateDraftDisplay();
    });
  });

  $("inspector").querySelectorAll("[data-face]").forEach(button => {
    button.addEventListener("click", () => {
      const id = Number(button.dataset.face);

      if (state.draftFaceIds.has(id)) {
        state.draftFaceIds.delete(id);
      } else {
        state.draftFaceIds.add(id);
      }

      renderInspector(item);
      updateFaceColors();
      rebuildCallouts();
    });
  });

  $("reviewerNote").addEventListener("input", event => {
    state.reviewerNote = event.target.value;
  });

  $("confirmReview").addEventListener("click", () => {
    saveDecision("confirmed");
  });

  $("rejectReview").addEventListener("click", () => {
    saveDecision("rejected");
  });

  $("clearDraft").addEventListener("click", () => {
    state.draftFeatureIds.clear();
    state.draftFaceIds.clear();
    state.reviewerNote = "";

    renderInspector(item);
    updateFaceColors();
    rebuildCallouts();
  });
}

function updateDraftDisplay() {
  const item = selectedAnnotation();

  if (item) {
    renderInspector(item);
  }

  updateFaceColors();
  rebuildCallouts();
}


/* =========================================================
   SELECTED FACE DETAILS
========================================================= */

function renderFaceInspector(faceId) {
  const geometryFace = state.geometryData.faces.find(
    face => Number(face.face_id) === Number(faceId)
  );

  const related = state.annotations.filter(item =>
    candidateFaceIds(item).includes(Number(faceId)) ||
    savedFaceIds(item).includes(Number(faceId))
  );

  $("inspector").innerHTML = `
    <div class="detail-row">
      <span>Selected STEP face</span>
      <span>${faceId}</span>
    </div>

    <div class="detail-row">
      <span>Surface type</span>
      <span>${textValue(geometryFace?.surface_type)}</span>
    </div>

    <div class="detail-row">
      <span>Area</span>
      <span>${textValue(geometryFace?.area)}</span>
    </div>

    <div class="detail-row">
      <span>Centroid</span>
      <span>${textValue(geometryFace?.centroid)}</span>
    </div>

    <div class="panel-heading">Related annotations</div>

    ${related.length
      ? related.map(item => `
          <button
            type="button"
            class="annotation-item"
            data-related="${html(item.annotation_id)}"
          >
            <div class="annotation-main">
              ${html(item.annotation_id)}
            </div>
            <div class="annotation-value">
              ${html(annotationLabel(item))}
            </div>
          </button>
        `).join("")
      : `<div class="empty">
          No automatic or saved annotation association exists for this face.
        </div>`
    }
  `;

  $("inspector").querySelectorAll("[data-related]").forEach(button => {
    button.addEventListener("click", () => {
      selectAnnotation(button.dataset.related);
    });
  });
}


/* =========================================================
   SAVE REVIEW DECISION
========================================================= */

async function saveDecision(status) {
  if (state.saving) return;

  const item = selectedAnnotation();

  if (!item) return;

  if (state.reviewData?.stale_decisions) {
    alert(
      "The drawing or STEP model changed. " +
      "The saved review decisions are stale."
    );
    return;
  }

  if (status === "confirmed" &&
      state.draftFeatureIds.size === 0 &&
      state.draftFaceIds.size === 0) {
    alert(
      "Select at least one CAD feature or STEP face before confirming."
    );
    return;
  }

  state.saving = true;

  const buttons = $("inspector").querySelectorAll("button");
  buttons.forEach(button => button.disabled = true);

  const message = $("saveMessage");

  if (message) {
    message.textContent = "Saving review decision…";
  }

  try {
    await postJSON("/api/review-decision", {
      annotation_id: item.annotation_id,
      status,
      selected_cad_feature_ids: [...state.draftFeatureIds],
      selected_face_ids: [...state.draftFaceIds],
      reviewer_note: state.reviewerNote
    });

    // Reload the server's persisted decision.
    state.reviewData = await getJSON("/api/review-data");
    state.annotations = state.reviewData.annotations;

    renderAnnotationList();
    renderSummary();

    selectAnnotation(item.annotation_id);

    $("headerStatus").textContent =
      `Saved ${item.annotation_id}: ${status}`;

  } catch (error) {
    console.error("Could not save review decision:", error);

    if (message) {
      message.textContent = `Save failed: ${error.message}`;
    }

    alert(`Could not save the review decision:\n${error.message}`);

  } finally {
    state.saving = false;
  }
}


/* =========================================================
   CLEAR SELECTION
========================================================= */

function clearSelection() {
  state.selectedAnnotationId = null;
  state.selectedFaceId = null;
  state.hoveredFaceId = null;

  state.draftFeatureIds.clear();
  state.draftFaceIds.clear();
  state.reviewerNote = "";

  renderAnnotationList();
  renderSummary();
  renderEmptyInspector();

  updateFaceColors();
  rebuildCallouts();

  $("headerStatus").textContent = "Selection cleared";
}


/* =========================================================
   START
========================================================= */

main();
