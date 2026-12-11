
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";

/*
 * 3D STEP PMI Viewer
 *
 * Reads:
 *   GET  /api/review-data
 *   POST /api/review-decision
 *   GET  /outputs/3d/face_mesh.json
 *   GET  /outputs/3d/3d_geometry.json
 *
 * Uses existing pipeline face IDs and review records.
 * Candidate associations remain suggestions until reviewed.
 */

const $ = id => document.getElementById(id);
const array = value => Array.isArray(value) ? value : [];

const state = {
  data: null,
  annotations: [],
  geometry: null,
  meshData: null,

  scene: null,
  camera: null,
  renderer: null,
  labelRenderer: null,
  controls: null,

  modelGroup: null,
  calloutGroup: null,
  faceMeshes: new Map(),
  faceRecords: new Map(),
  raycastObjects: [],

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
  modelRadius: 1,
  resizeObserver: null
};


/* -----------------------------------------------------------
   HELPERS
----------------------------------------------------------- */

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, char => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;"
  })[char]);
}

function safeText(value) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }

  if (typeof value === "object") {
    return escapeHTML(JSON.stringify(value));
  }

  return escapeHTML(value);
}

function annotationText(item) {
  return item.value ||
    item.description ||
    item.annotation_type ||
    item.annotation_id;
}

function selectedAnnotation() {
  return state.annotations.find(
    item => item.annotation_id === state.selectedAnnotationId
  ) || null;
}

function savedReview(item) {
  return item?.review || {
    status: "unreviewed",
    selected_cad_feature_ids: [],
    selected_face_ids: [],
    reviewer_note: ""
  };
}

function reviewStatus(item) {
  return savedReview(item).status || "unreviewed";
}

function candidateRecords(item) {
  return array(item?.feature_candidates).flatMap(link =>
    array(link.candidates).map(candidate => ({
      ...candidate,
      drawing_feature_id: link.feature_id
    }))
  );
}

function candidateFaceIds(item) {
  return [...new Set(
    candidateRecords(item).flatMap(candidate =>
      array(candidate.face_ids).map(Number)
    )
  )].filter(Number.isFinite);
}

function savedFaceIds(item) {
  return array(savedReview(item).selected_face_ids)
    .map(Number)
    .filter(Number.isFinite);
}

function allAssociatedFaceIds(item) {
  const draftFaces =
    item?.annotation_id === state.selectedAnnotationId
      ? [...state.draftFaceIds]
      : [];

  return [...new Set([
    ...candidateFaceIds(item),
    ...savedFaceIds(item),
    ...draftFaces
  ])];
}

function getFaceCentroid(faceId) {
  const face = state.faceRecords.get(Number(faceId));
  const point = face?.centroid;

  if (!point) return null;

  const x = Number(point.x);
  const y = Number(point.y);
  const z = Number(point.z);

  if (![x, y, z].every(Number.isFinite)) {
    return null;
  }

  return new THREE.Vector3(x, y, z);
}

function averageFaceCentroid(faceIds) {
  const points = faceIds
    .map(getFaceCentroid)
    .filter(Boolean);

  if (!points.length) return null;

  const result = new THREE.Vector3();

  points.forEach(point => result.add(point));

  return result.divideScalar(points.length);
}

function confidenceText(value) {
  if (value === null || value === undefined || value === "") {
    return "Not available";
  }

  if (typeof value === "number") {
    return `${(value * 100).toFixed(1)}%`;
  }

  return safeText(value);
}

async function getJSON(url) {
  const response = await fetch(url, { cache: "no-store" });

  if (!response.ok) {
    throw new Error(`${url}: HTTP ${response.status}`);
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


/* -----------------------------------------------------------
   INITIALIZATION
----------------------------------------------------------- */

async function main() {
  try {
    const [review, meshData, geometry] = await Promise.all([
      getJSON("/api/review-data"),
      getJSON("/outputs/3d/face_mesh.json"),
      getJSON("/outputs/3d/3d_geometry.json")
    ]);

    if (!Array.isArray(review.annotations)) {
      throw new Error("Review API did not return annotations.");
    }

    if (!Array.isArray(meshData.faces) || !meshData.faces.length) {
      throw new Error("No STEP face meshes found in face_mesh.json.");
    }

    if (!Array.isArray(geometry.faces)) {
      throw new Error("3d_geometry.json has no faces array.");
    }

    state.data = review;
    state.annotations = review.annotations;
    state.meshData = meshData;
    state.geometry = geometry;

    geometry.faces.forEach(face => {
      state.faceRecords.set(Number(face.face_id), face);
    });

    initializeThree();
    bindControls();
    renderAnnotationList();
    renderSummary();
    renderInspectorMessage();
    rebuildCallouts();

    $("loading").style.display = "none";

    $("headerStatus").textContent =
      `${state.annotations.length} annotations · ` +
      `${meshData.faces.length} STEP faces`;

    console.info("3D PMI viewer ready", {
      annotations: state.annotations.length,
      geometryFaces: geometry.faces.length,
      meshFaces: meshData.faces.length,
      reviewDataStale: review.stale_decisions
    });

  } catch (error) {
    console.error(error);

    $("loading").classList.add("error");
    $("loading").textContent =
      `VIEWER INITIALIZATION FAILED\n\n${error.stack || error.message}`;

    $("headerStatus").textContent = "Viewer failed to initialize";
  }
}


/* -----------------------------------------------------------
   THREE.JS SCENE
----------------------------------------------------------- */

function initializeThree() {
  const viewport = $("viewport");
  const canvas = $("viewer");

  state.scene = new THREE.Scene();
  state.scene.background = new THREE.Color(0x182331);

  state.camera = new THREE.PerspectiveCamera(42, 1, 0.001, 100000);

  state.renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false
  });

  state.renderer.setPixelRatio(
    Math.min(window.devicePixelRatio || 1, 2)
  );

  state.scene.add(
    new THREE.HemisphereLight(0xffffff, 0x64748b, 2.1)
  );

  const key = new THREE.DirectionalLight(0xffffff, 2.0);
  key.position.set(5, 8, 10);
  state.scene.add(key);

  const fill = new THREE.DirectionalLight(0xffffff, 0.8);
  fill.position.set(-7, -3, -5);
  state.scene.add(fill);

  state.controls = new OrbitControls(
    state.camera,
    state.renderer.domElement
  );

  state.controls.enableDamping = true;
  state.controls.dampingFactor = 0.075;
  state.controls.screenSpacePanning = true;

  state.modelGroup = new THREE.Group();
  state.calloutGroup = new THREE.Group();

  state.scene.add(state.modelGroup);
  state.scene.add(state.calloutGroup);

  state.labelRenderer = new CSS2DRenderer();
  state.labelRenderer.setSize(
    viewport.clientWidth,
    viewport.clientHeight
  );

  state.labelRenderer.domElement.id = "threeLabelLayer";
  state.labelRenderer.domElement.style.position = "absolute";
  state.labelRenderer.domElement.style.inset = "0";
  state.labelRenderer.domElement.style.pointerEvents = "none";

  $("labelRenderer").appendChild(
    state.labelRenderer.domElement
  );

  buildFaceMeshes();
  fitCamera();

  state.resizeObserver = new ResizeObserver(resizeViewer);
  state.resizeObserver.observe(viewport);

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


/* -----------------------------------------------------------
   STEP FACE MESHES
----------------------------------------------------------- */

function buildFaceMeshes() {
  const baseColor = new THREE.Color(0x9ba8b5);

  state.meshData.faces.forEach(record => {
    const faceId = Number(record.face_id);

    if (!Number.isFinite(faceId)) return;

    if (!Array.isArray(record.vertices) ||
        !Array.isArray(record.triangles)) {
      console.warn("Invalid mesh record:", faceId);
      return;
    }

    const positions = record.vertices.flat().map(Number);
    const indices = record.triangles.flat().map(Number);

    if (!positions.length || !indices.length) return;

    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3)
    );

    geometry.setIndex(indices);
    geometry.computeVertexNormals();

    const material = new THREE.MeshStandardMaterial({
      color: baseColor,
      roughness: 0.55,
      metalness: 0.08,
      side: THREE.DoubleSide
    });

    const mesh = new THREE.Mesh(geometry, material);

    mesh.userData.faceId = faceId;

    state.modelGroup.add(mesh);
    state.faceMeshes.set(faceId, mesh);
    state.raycastObjects.push(mesh);
  });

  if (!state.raycastObjects.length) {
    throw new Error("No valid STEP meshes could be rendered.");
  }

  const bounds = new THREE.Box3().setFromObject(state.modelGroup);

  bounds.getCenter(state.modelCenter);

  const size = bounds.getSize(new THREE.Vector3());

  state.modelRadius = Math.max(size.length() / 2, 0.001);

  // Center the CAD model in the scene.
  state.modelGroup.position.copy(
    state.modelCenter.clone().multiplyScalar(-1)
  );

  console.info("STEP geometry rendered", {
    renderedFaces: state.faceMeshes.size,
    modelBounds: size.toArray()
  });
}


/* -----------------------------------------------------------
   CAMERA
----------------------------------------------------------- */

function fitCamera() {
  const viewport = $("viewport");
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;

  if (!width || !height) return;

  const verticalFov = THREE.MathUtils.degToRad(
    state.camera.fov
  );

  const horizontalFov = 2 * Math.atan(
    Math.tan(verticalFov / 2) * width / height
  );

  const limitingFov = Math.min(verticalFov, horizontalFov);

  const distance =
    state.modelRadius / Math.sin(limitingFov / 2) * 1.55;

  state.camera.position.set(
    distance * 1.65,
    distance * 1.25,
    distance * 1.7
  );

  state.camera.near = Math.max(
    state.modelRadius / 1000,
    0.0001
  );

  state.camera.far = Math.max(
    state.modelRadius * 1000,
    1000
  );

  state.camera.up.set(0, 1, 0);
  state.camera.updateProjectionMatrix();

  state.controls.target.set(0, 0, 0);
  state.controls.update();
}

function resizeViewer() {
  const viewport = $("viewport");
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;

  if (!width || !height) return;

  state.camera.aspect = width / height;
  state.camera.updateProjectionMatrix();

  state.renderer.setSize(width, height, false);
  state.labelRenderer.setSize(width, height);
}


/* -----------------------------------------------------------
   ANNOTATION-TO-FACE MAPPING
----------------------------------------------------------- */

function anchorForAnnotation(item) {
  const faceIds = allAssociatedFaceIds(item);

  return averageFaceCentroid(faceIds);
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

function calloutText(item) {
  const value = annotationText(item);

  return value.length > 52
    ? `${value.slice(0, 49)}…`
    : value;
}

function clearCalloutObjects() {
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
  clearCalloutObjects();

  if (!state.labelsVisible) return;

  const visibleItems = state.annotations.filter(item => {
    const category = item.category;

    const isPMI = [
      "dimension",
      "gdt",
      "manufacturing_note",
      "geometric_feature"
    ].includes(category);

    return isPMI && anchorForAnnotation(item);
  });

  visibleItems.forEach((item, index) => {
    const anchor = anchorForAnnotation(item);

    if (!anchor) return;

    // Meshes are centered by modelGroup. Callouts are in scene space.
    const anchorWorld = anchor.clone().sub(state.modelCenter);

    const angle = index * 2.399963229728653;

    const direction = new THREE.Vector3(
      Math.cos(angle),
      0.55 + (index % 3) * 0.2,
      Math.sin(angle)
    ).normalize();

    const offsetDistance = state.modelRadius * (
      0.32 + (index % 4) * 0.07
    );

    const labelPosition = anchorWorld.clone().add(
      direction.multiplyScalar(offsetDistance)
    );

    const color = calloutColor(item);

    const lineGeometry = new THREE.BufferGeometry().setFromPoints([
      anchorWorld,
      labelPosition
    ]);

    const lineMaterial = new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity: 0.95
    });

    const leader = new THREE.Line(
      lineGeometry,
      lineMaterial
    );

    state.calloutGroup.add(leader);

    const element = document.createElement("button");

    element.type = "button";
    element.className = "pmi-label";

    if (item.annotation_id === state.selectedAnnotationId) {
      element.classList.add("selected");
    }

    if (reviewStatus(item) === "confirmed") {
      element.classList.add("confirmed");
    }

    element.innerHTML = `
      ${escapeHTML(calloutText(item))}
      <span class="label-id">
        ${escapeHTML(item.annotation_id)}
        · ${escapeHTML(reviewStatus(item))}
      </span>
    `;

    element.title =
      `${item.annotation_id}: ${annotationText(item)}`;

    element.addEventListener("click", event => {
      event.stopPropagation();
      selectAnnotation(item.annotation_id);
    });

    const label = new CSS2DObject(element);

    label.position.copy(labelPosition);

    state.calloutGroup.add(label);
  });
}


/* -----------------------------------------------------------
   FACE COLORING
----------------------------------------------------------- */

function updateFaceColors() {
  const item = selectedAnnotation();

  const candidateFaces = new Set(
    candidateFaceIds(item)
  );

  const savedFaces = new Set(
    savedFaceIds(item)
  );

  for (const [faceId, mesh] of state.faceMeshes) {
    let color = 0x9ba8b5;

    if (candidateFaces.has(faceId)) {
      color = 0xf4a261;
    }

    if (savedFaces.has(faceId)) {
      color = 0x55d6a0;
    }

    if (state.draftFaceIds.has(faceId)) {
      color = 0x55d6a0;
    }

    if (faceId === state.hoveredFaceId) {
      color = 0x33c6e8;
    }

    if (faceId === state.selectedFaceId) {
      color = 0xffd166;
    }

    mesh.material.color.setHex(color);
    mesh.material.wireframe = state.wireframe;
  }
}


/* -----------------------------------------------------------
   FACE PICKING
----------------------------------------------------------- */

function bindFacePicking() {
  const canvas = $("viewer");
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  let down = null;

  function getFace(event) {
    const rect = canvas.getBoundingClientRect();

    pointer.x =
      ((event.clientX - rect.left) / rect.width) * 2 - 1;

    pointer.y =
      -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointer, state.camera);

    const hits = raycaster.intersectObjects(
      state.raycastObjects,
      false
    );

    return hits.length
      ? Number(hits[0].object.userData.faceId)
      : null;
  }

  canvas.addEventListener("pointerdown", event => {
    down = {
      x: event.clientX,
      y: event.clientY,
      button: event.button
    };
  });

  canvas.addEventListener("pointerup", event => {
    if (!down) return;

    const moved = Math.hypot(
      event.clientX - down.x,
      event.clientY - down.y
    ) > 5;

    const button = down.button;
    down = null;

    if (moved || button !== 0 || event.button !== 0) return;

    const faceId = getFace(event);

    if (faceId !== null) {
      selectFace(faceId);
    }
  });

  canvas.addEventListener("pointermove", event => {
    if (down) return;

    const faceId = getFace(event);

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
  } else {
    renderFaceInspector(faceId);
  }

  updateFaceColors();
}


/* -----------------------------------------------------------
   ANNOTATION LIST AND FILTERS
----------------------------------------------------------- */

function renderAnnotationList() {
  const list = $("annotationList");

  const filtered = state.annotations.filter(item =>
    state.filter === "all" || item.category === state.filter
  );

  if (!filtered.length) {
    list.innerHTML =
      `<div class="empty">No annotations in this category.</div>`;
    return;
  }

  list.innerHTML = filtered.map(item => {
    const isActive =
      item.annotation_id === state.selectedAnnotationId;

    const faceCount = candidateFaceIds(item).length;

    return `
      <button
        class="annotation-item ${isActive ? "active" : ""}"
        data-annotation="${escapeHTML(item.annotation_id)}"
        type="button"
      >
        <div class="annotation-main">
          ${escapeHTML(item.annotation_id)}
          · ${escapeHTML(item.category)}
        </div>

        <div class="annotation-value">
          ${escapeHTML(annotationText(item))}
        </div>

        <span class="status ${escapeHTML(reviewStatus(item))}">
          ${escapeHTML(reviewStatus(item))}
        </span>

        <div class="annotation-meta">
          ${faceCount} candidate faces
          ${item.view ? ` · ${escapeHTML(item.view)}` : ""}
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

  const mapped = state.annotations.filter(
    item => allAssociatedFaceIds(item).length > 0
  ).length;

  $("reviewSummary").innerHTML = `
    <span class="pill">${total} annotations</span>
    <span class="pill">${mapped} with face candidates</span>
    <span class="pill">${confirmed} confirmed</span>
    <span class="pill">${rejected} rejected</span>
  `;
}

function bindControls() {
  $("filters").querySelectorAll("[data-filter]").forEach(button => {
    button.addEventListener("click", () => {
      state.filter = button.dataset.filter;

      $("filters").querySelectorAll(".filter").forEach(item => {
        item.classList.toggle("active", item === button);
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


/* -----------------------------------------------------------
   SELECT ANNOTATION
----------------------------------------------------------- */

function selectAnnotation(annotationId) {
  const item = state.annotations.find(
    record => record.annotation_id === annotationId
  );

  if (!item) return;

  state.selectedAnnotationId = annotationId;
  state.selectedFaceId = null;

  const review = savedReview(item);

  state.draftFeatureIds = new Set(
    array(review.selected_cad_feature_ids)
  );

  state.draftFaceIds = new Set(
    savedFaceIds(item)
  );

  state.reviewerNote = review.reviewer_note || "";

  renderAnnotationList();
  renderInspector(item);
  updateFaceColors();
  rebuildCallouts();

  $("headerStatus").textContent =
    `${annotationId} · ${item.category} · ${reviewStatus(item)}`;
}


/* -----------------------------------------------------------
   ANNOTATION INSPECTOR
----------------------------------------------------------- */

function renderInspectorMessage() {
  $("inspector").innerHTML = `
    <div class="empty">
      Select a PMI annotation to inspect its suggested STEP faces.
      Click a face in the 3D model to add it to the draft association.
    </div>
  `;
}

function renderInspector(item) {
  const candidates = candidateRecords(item);
  const candidateFaces = candidateFaceIds(item);
  const selectedFaces = [...state.draftFaceIds];

  const featureHTML = candidates.length
    ? candidates.map(candidate => {
        const id = candidate.cad_feature_id;
        const checked = state.draftFeatureIds.has(id);

        return `
          <label class="detail-row">
            <span>
              <input
                type="checkbox"
                data-feature="${escapeHTML(id)}"
                ${checked ? "checked" : ""}
              >
              ${escapeHTML(id)}
            </span>
            <span>${escapeHTML(candidate.cad_feature_type)}</span>
          </label>
        `;
      }).join("")
    : `<div class="empty">No automatic CAD feature candidates.</div>`;

  const faceHTML = candidateFaces.length
    ? candidateFaces.map(id => `
        <button
          type="button"
          class="face-chip ${state.draftFaceIds.has(id) ? "selected" : ""}"
          data-face="${id}"
        >Face ${id}</button>
      `).join("")
    : `<div class="empty">
        No automatic face candidates. Select faces directly on the model.
      </div>`;

  const stale = Boolean(state.data?.stale_decisions);

  $("inspector").innerHTML = `
    <div class="detail-row">
      <span>Annotation</span>
      <span>${escapeHTML(item.annotation_id)}</span>
    </div>

    <div class="detail-row">
      <span>Category</span>
      <span>${escapeHTML(item.category)}</span>
    </div>

    <div class="detail-row">
      <span>Value</span>
      <span>${escapeHTML(annotationText(item))}</span>
    </div>

    <div class="detail-row">
      <span>View</span>
      <span>${safeText(item.view)}</span>
    </div>

    <div class="detail-row">
      <span>Recognition confidence</span>
      <span>${confidenceText(item.recognition_confidence)}</span>
    </div>

    <div class="detail-row">
      <span>Review status</span>
      <span>${escapeHTML(reviewStatus(item))}</span>
    </div>

    <div class="panel-heading">CAD feature candidates</div>
    <div id="featureChoices">${featureHTML}</div>

    <div class="panel-heading">STEP face candidates</div>
    <div>${faceHTML}</div>

    <div class="detail-row">
      <span>Draft features</span>
      <span>${state.draftFeatureIds.size}</span>
    </div>

    <div class="detail-row">
      <span>Draft faces</span>
      <span>${selectedFaces.join(", ") || "None"}</span>
    </div>

    <div class="panel-heading">Reviewer note</div>

    <textarea
      id="reviewerNote"
      maxlength="4000"
      placeholder="Explain the association or ambiguity..."
    >${escapeHTML(state.reviewerNote)}</textarea>

    <div class="actions">
      <button class="action confirm" id="confirmReview"
        ${stale ? "disabled" : ""}>Confirm</button>

      <button class="action reject" id="rejectReview"
        ${stale ? "disabled" : ""}>Reject</button>

      <button class="action" id="clearDraft"
        ${stale ? "disabled" : ""}>Clear draft</button>
    </div>

    <div class="empty" id="saveMessage">
      ${stale
        ? "Source drawing or STEP model changed. Saved decisions are stale."
        : "Candidate mappings are suggestions. Confirm only after checking the model."}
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

      updateDraftSummary();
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
  });
}

function updateDraftSummary() {
  const item = selectedAnnotation();
  if (item) renderInspector(item);
  updateFaceColors();
}


/* -----------------------------------------------------------
   FACE INSPECTOR
----------------------------------------------------------- */

function renderFaceInspector(faceId) {
  const face = state.faceRecords.get(Number(faceId));

  if (!face) return;

  const related = state.annotations.filter(item =>
    candidateFaceIds(item).includes(Number(faceId)) ||
    savedFaceIds(item).includes(Number(faceId))
  );

  $("inspector").innerHTML = `
    <div class="detail-row">
      <span>Selected face</span>
      <span>${faceId}</span>
    </div>

    <div class="detail-row">
      <span>Surface</span>
      <span>${safeText(face.surface_type)}</span>
    </div>

    <div class="detail-row">
      <span>Area</span>
      <span>${safeText(face.area)}</span>
    </div>

    <div class="detail-row">
      <span>Centroid</span>
      <span>${safeText(face.centroid)}</span>
    </div>

    <div class="panel-heading">Related PMI annotations</div>

    ${related.length
      ? related.map(item => `
          <button
            class="annotation-item"
            type="button"
            data-related="${escapeHTML(item.annotation_id)}"
          >
            <div class="annotation-main">
              ${escapeHTML(item.annotation_id)}
            </div>
            <div class="annotation-value">
              ${escapeHTML(annotationText(item))}
            </div>
          </button>
        `).join("")
      : `<div class="empty">No candidate or saved annotation is linked to this face.</div>`
    }
  `;

  $("inspector").querySelectorAll("[data-related]").forEach(button => {
    button.addEventListener("click", () => {
      selectAnnotation(button.dataset.related);
    });
  });
}


/* -----------------------------------------------------------
   SAVE REVIEW DECISION
----------------------------------------------------------- */

async function saveDecision(status) {
  if (state.saving) return;

  const item = selectedAnnotation();

  if (!item) return;

  if (state.data?.stale_decisions) {
    alert("The source drawing or STEP model has changed. Review decisions are stale.");
    return;
  }

  if (status === "confirmed" &&
      !state.draftFeatureIds.size &&
      !state.draftFaceIds.size) {
    alert("Select at least one CAD feature or STEP face before confirming.");
    return;
  }

  state.saving = true;

  const buttons = $("inspector").querySelectorAll("button");
  buttons.forEach(button => button.disabled = true);

  const message = $("saveMessage");

  if (message) message.textContent = "Saving decision…";

  try {
    await postJSON("/api/review-decision", {
      annotation_id: item.annotation_id,
      status,
      selected_cad_feature_ids: [...state.draftFeatureIds],
      selected_face_ids: [...state.draftFaceIds],
      reviewer_note: state.reviewerNote
    });

    // Reload the backend's persisted decisions.
    state.data = await getJSON("/api/review-data");
    state.annotations = state.data.annotations;

    const refreshed = state.annotations.find(
      record => record.annotation_id === item.annotation_id
    );

    renderAnnotationList();
    renderSummary();

    if (refreshed) {
      selectAnnotation(refreshed.annotation_id);
    }

    rebuildCallouts();

  } catch (error) {
    console.error("Review save failed:", error);

    if (message) {
      message.textContent = `Save failed: ${error.message}`;
    }

    alert(`Could not save review:\n${error.message}`);

  } finally {
    state.saving = false;
  }
}


/* -----------------------------------------------------------
   CLEAR SELECTION
----------------------------------------------------------- */

function clearSelection() {
  state.selectedAnnotationId = null;
  state.selectedFaceId = null;
  state.hoveredFaceId = null;

  state.draftFeatureIds.clear();
  state.draftFaceIds.clear();
  state.reviewerNote = "";

  renderAnnotationList();
  renderSummary();
  renderInspectorMessage();
  updateFaceColors();
  rebuildCallouts();

  $("headerStatus").textContent = "Selection cleared";
}


/* -----------------------------------------------------------
   START VIEWER
----------------------------------------------------------- */

main();
