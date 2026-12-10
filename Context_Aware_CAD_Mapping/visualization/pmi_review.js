
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = id => document.getElementById(id);
const asArray = value => Array.isArray(value) ? value : [];

const escapeHTML = value => String(value ?? "").replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
}[c]));

const display = value => {
  if (value === null || value === undefined || value === "") return "—";
  return typeof value === "object"
    ? escapeHTML(JSON.stringify(value))
    : escapeHTML(value);
};

const row = (key, value) =>
  `<div class="data-row"><span class="key">${escapeHTML(key)}</span><span class="value">${value ?? "—"}</span></div>`;

const section = (heading, content) =>
  `<div class="section"><div class="section-title">${escapeHTML(heading)}</div>${content}</div>`;

const empty = message => `<div class="muted">${escapeHTML(message)}</div>`;

const state = {
  reviewData: null,
  annotations: [],
  selectedAnnotationId: null,
  selectedFaceId: null,
  hoveredFaceId: null,
  draftFeatureIds: new Set(),
  draftFaceIds: new Set(),
  reviewerNote: "",
  saving: false,
  wireframe: false,
  faceMeshes: new Map(),
  faceById: new Map(),
  raycastObjects: [],
  relatedAnnotationIds: new Set()
};

function showError(error) {
  console.error(error);
  const loading = $("loading");
  loading.classList.add("error");
  loading.textContent =
    "PMI REVIEW VIEWER FAILED TO INITIALIZE\n\n" +
    (error?.stack || error?.message || String(error));
  $("headerStatus").textContent = "Viewer initialization failed";
}

async function getJSON(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`GET ${url} failed: HTTP ${response.status}`);
  }
  return response.json();
}

async function postJSON(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  const result = await response.json();

  if (!response.ok) {
    throw new Error(result.error || `POST ${url} failed: HTTP ${response.status}`);
  }

  return result;
}

function getSelectedAnnotation() {
  return state.annotations.find(
    item => item.annotation_id === state.selectedAnnotationId
  ) || null;
}

function getCandidates(annotation) {
  return asArray(annotation?.feature_candidates).flatMap(link =>
    asArray(link.candidates).map(candidate => ({
      ...candidate,
      drawing_feature_id: link.feature_id
    }))
  );
}

function getCandidateFaces(annotation) {
  return [...new Set(getCandidates(annotation).flatMap(candidate =>
    asArray(candidate.face_ids).map(Number)
  ))].filter(Number.isFinite);
}

function getSavedReview(annotation) {
  return annotation?.review || {
    status: "unreviewed",
    selected_cad_feature_ids: [],
    selected_face_ids: [],
    reviewer_note: ""
  };
}

function statusLabel(annotation) {
  return getSavedReview(annotation).status || "unreviewed";
}

function addReviewStyles() {
  if ($("pmiReviewStyles")) return;

  const style = document.createElement("style");
  style.id = "pmiReviewStyles";
  style.textContent = `
    .annotation-hotspot {
      position:absolute; display:block; padding:0;
      border:2px solid rgba(245,158,11,.85);
      background:rgba(245,158,11,.12);
      cursor:pointer; pointer-events:auto; z-index:5;
    }
    .annotation-hotspot:hover,
    .annotation-hotspot.active {
      border:3px solid #eab308;
      background:rgba(234,179,8,.24);
    }
    .annotation-hotspot.related {
      border-color:#38bdf8;
      background:rgba(56,189,248,.18);
    }
    .annotation-hotspot.reviewed {
      border-color:#16a34a;
    }
    .review-controls { display:grid; gap:10px; margin-top:12px; }
    .review-controls label { display:flex; gap:8px; align-items:flex-start; }
    .review-controls textarea {
      width:100%; min-height:76px; resize:vertical;
      box-sizing:border-box; padding:9px; border-radius:7px;
    }
    .review-actions { display:flex; gap:8px; flex-wrap:wrap; }
    .review-actions button, .review-chip {
      border:1px solid #64748b; border-radius:7px;
      padding:7px 10px; cursor:pointer;
      background:transparent; color:inherit;
    }
    .review-actions button:disabled { opacity:.5; cursor:wait; }
    .review-actions .confirm { background:#166534; color:white; border-color:#166534; }
    .review-actions .reject { background:#991b1b; color:white; border-color:#991b1b; }
    .review-chip.selected { background:#166534; color:white; border-color:#166534; }
    .review-chip.candidate { border-color:#d97706; }
    .review-summary { display:flex; gap:12px; flex-wrap:wrap; margin:8px 0; }
    .review-summary span { font-size:12px; opacity:.85; }
    .review-warning { color:#b45309; font-weight:600; }
    .annotation-row { text-align:left; width:100%; cursor:pointer; }
    .annotation-row.active { outline:2px solid #eab308; }
    .annotation-row .status { display:inline-block; margin-top:5px; }
    .review-help { font-size:12px; opacity:.75; line-height:1.45; }
  `;
  document.head.appendChild(style);
}

function prepareLayout() {
  addReviewStyles();

  const heading = document.querySelector("#featureList")
    ?.parentElement?.querySelector(".section-title");

  if (heading) heading.textContent = "Drawing annotations · interactive review";

  // These old lists are replaced by one annotation-level review list.
  for (const id of [
    "dimensionList", "gdtList", "notesList",
    "textList", "uncertaintyList"
  ]) {
    const element = $(id);
    if (element) {
      const sectionElement = element.closest(".section");
      if (sectionElement) sectionElement.style.display = "none";
      else element.style.display = "none";
    }
  }

  const list = $("featureList");
  if (list) list.innerHTML = "";

  const drawingStage = $("drawingStage");
  if (drawingStage) {
    drawingStage.style.position = "relative";
  }

  const overlay = $("drawingOverlay");
  if (overlay) {
    overlay.style.pointerEvents = "none";
    overlay.style.position = "absolute";
    overlay.style.inset = "0";
  }
    const list = $("featureList");
  if (list && !$("reviewSummary")) {
    const summary = document.createElement("div");
    summary.id = "reviewSummary";
    summary.className = "review-summary";
    list.parentElement.insertBefore(summary, list);
  }
}

function updateSummary() {
  const total = state.annotations.length;
  const confirmed = state.annotations.filter(
    item => statusLabel(item) === "confirmed"
  ).length;
  const rejected = state.annotations.filter(
    item => statusLabel(item) === "rejected"
  ).length;
  const unreviewed = total - confirmed - rejected;

  const summary = $("reviewSummary");
  if (summary) {
    summary.innerHTML = `
      <span>${total} annotations</span>
      <span>${confirmed} confirmed</span>
      <span>${rejected} rejected</span>
      <span>${unreviewed} pending</span>
    `;
  }

  $("headerStatus").textContent =
    `${total} drawing annotations · ${confirmed} confirmed · ${unreviewed} pending`;
}

function renderAnnotationList() {
  const list = $("featureList");
  if (!list) return;

  list.innerHTML = state.annotations.map(annotation => {
    const id = annotation.annotation_id;
    const selected = id === state.selectedAnnotationId;
    const candidates = getCandidates(annotation).length;
    const faces = getCandidateFaces(annotation).length;
    const status = statusLabel(annotation);
    const label = annotation.value || annotation.description || "(No recognized text)";

    return `
      <button type="button"
        class="feature-item annotation-row ${selected ? "active" : ""}"
        data-annotation-id="${escapeHTML(id)}">
        <div class="feature-name">
          ${escapeHTML(id)} · ${escapeHTML(annotation.category)}
        </div>
        <div class="feature-sub">${escapeHTML(label)}</div>
        <span class="status">${escapeHTML(status)}</span>
        <div class="feature-sub">
          ${candidates} CAD candidates · ${faces} suggested faces
          ${annotation.view ? " · " + escapeHTML(annotation.view) : ""}
        </div>
      </button>
    `;
  }).join("");

  list.querySelectorAll("[data-annotation-id]").forEach(button => {
    button.addEventListener("click", () =>
      selectAnnotation(button.dataset.annotationId)
    );
  });
}

function renderDrawingHotspots() {
  const overlay = $("drawingOverlay");
  if (!overlay) return;

  overlay.innerHTML = "";

  for (const annotation of state.annotations) {
    const box = annotation.bounding_box;
    if (!box) continue;

    const values = [
      Number(box.x_min), Number(box.y_min),
      Number(box.x_max), Number(box.y_max)
    ];

    if (values.some(value => !Number.isFinite(value))) continue;

    const [x1, y1, x2, y2] = values;
    if (x2 <= x1 || y2 <= y1) continue;

    // Drawing annotation coordinates are normalized to 0–1000.
    const left = Math.max(0, x1 / 10);
    const top = Math.max(0, y1 / 10);
    const right = Math.min(100, x2 / 10);
    const bottom = Math.min(100, y2 / 10);

    if (right <= left || bottom <= top) continue;

    const button = document.createElement("button");
    button.type = "button";
    button.className = "annotation-hotspot";
    button.dataset.annotationId = annotation.annotation_id;
    button.title = `${annotation.annotation_id}: ${annotation.value || annotation.category}`;
    button.setAttribute("aria-label", button.title);

    button.style.left = `${left}%`;
    button.style.top = `${top}%`;
    button.style.width = `${right - left}%`;
    button.style.height = `${bottom - top}%`;

    if (statusLabel(annotation) === "confirmed") {
      button.classList.add("reviewed");
    }

    button.addEventListener("click", () =>
      selectAnnotation(annotation.annotation_id)
    );

    overlay.appendChild(button);
  }

  updateHotspotHighlights();
}

function updateHotspotHighlights() {
  document.querySelectorAll(".annotation-hotspot").forEach(button => {
    const id = button.dataset.annotationId;
    button.classList.toggle("active", id === state.selectedAnnotationId);
    button.classList.toggle(
      "related",
      state.relatedAnnotationIds.has(id) && id !== state.selectedAnnotationId
    );
  });
}

function setupThreeScene(meshData, geometryData) {
  const viewport = document.querySelector(".viewport");
  const canvas = $("viewer");

  if (!viewport || !canvas) {
    throw new Error("The existing .viewport or #viewer element is missing from index.html.");
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf1f5f9);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 100000);
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true
  });

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

  scene.add(new THREE.HemisphereLight(0xffffff, 0x64748b, 2));

  const light = new THREE.DirectionalLight(0xffffff, 2);
  light.position.set(5, 8, 10);
  scene.add(light);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  const baseColor = new THREE.Color(0x7895b2);
  const candidateColor = new THREE.Color(0xf4a261);
  const selectedColor = new THREE.Color(0xeab308);
  const confirmedColor = new THREE.Color(0x16a34a);
  const hoverColor = new THREE.Color(0x06b6d4);
  const relatedColor = new THREE.Color(0xef4444);

  for (const face of asArray(geometryData.faces)) {
    state.faceById.set(Number(face.face_id), face);
  }

  for (const record of asArray(meshData.faces)) {
    const faceId = Number(record.face_id);

    if (!Array.isArray(record.vertices) || !Array.isArray(record.triangles)) {
      console.warn("Skipping invalid face mesh:", faceId);
      continue;
    }

    const positions = record.vertices.flat();
    const indices = record.triangles.flat();

    if (!positions.length || !indices.length) continue;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3)
    );
    geometry.setIndex(indices);
    geometry.computeVertexNormals();

    const material = new THREE.MeshStandardMaterial({
      color: baseColor,
      roughness: 0.62,
      metalness: 0.12,
      side: THREE.DoubleSide
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.userData.faceId = faceId;

    state.faceMeshes.set(faceId, mesh);
    state.raycastObjects.push(mesh);
    scene.add(mesh);
  }

  if (!state.raycastObjects.length) {
    throw new Error("No valid STEP face meshes were loaded.");
  }

  const bounds = new THREE.Box3();
  for (const mesh of state.raycastObjects) bounds.expandByObject(mesh);

  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3());
  const radius = Math.max(size.length() / 2, 0.001);

  for (const mesh of state.raycastObjects) {
    mesh.position.sub(center);
  }

  const viewDirection = new THREE.Vector3(1.8, -2.2, 1.7).normalize();

  function fitCamera() {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!width || !height) return;

    const vFov = THREE.MathUtils.degToRad(camera.fov);
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * width / height);
    const distance = radius / Math.sin(Math.min(vFov, hFov) / 2) * 1.25;

    camera.position.copy(viewDirection.clone().multiplyScalar(distance));
    camera.near = Math.max(radius / 1000, 0.0001);
    camera.far = radius * 1000;
    camera.updateProjectionMatrix();

    controls.target.set(0, 0, 0);
    controls.update();
  }

  function resize() {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!width || !height) return;

    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  function updateFaceColors() {
    const annotation = getSelectedAnnotation();
    const candidateFaces = new Set(getCandidateFaces(annotation));
    const savedFaces = new Set(
      asArray(getSavedReview(annotation).selected_face_ids).map(Number)
    );

    for (const [faceId, mesh] of state.faceMeshes) {
      let color = baseColor;

      if (candidateFaces.has(faceId)) color = candidateColor;
      if (savedFaces.has(faceId) || state.draftFaceIds.has(faceId)) {
        color = confirmedColor;
      }
      if (faceId === state.selectedFaceId) color = selectedColor;
      if (faceId === state.hoveredFaceId && faceId !== state.selectedFaceId) {
        color = hoverColor;
      }

      mesh.material.color.copy(color);
      mesh.material.wireframe = state.wireframe;
    }
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  function faceAt(event) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;

    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(state.raycastObjects, false);

    return hits.length ? hits[0].object.userData.faceId : null;
  }

  let pointerDown = null;

  canvas.addEventListener("pointerdown", event => {
    pointerDown = { x: event.clientX, y: event.clientY };
  });

  canvas.addEventListener("pointerup", event => {
    if (!pointerDown) return;

    const dragged = Math.hypot(
      event.clientX - pointerDown.x,
      event.clientY - pointerDown.y
    ) > 5;

    pointerDown = null;
    if (dragged || event.button !== 0) return;

    const faceId = faceAt(event);
    if (faceId !== null) selectFace(faceId);
  });

  canvas.addEventListener("pointermove", event => {
    if (pointerDown) return;

    const faceId = faceAt(event);
    if (faceId !== state.hoveredFaceId) {
      state.hoveredFaceId = faceId;
      updateFaceColors();
    }

    canvas.style.cursor = faceId === null ? "default" : "pointer";
  });

  canvas.addEventListener("pointerleave", () => {
    state.hoveredFaceId = null;
    updateFaceColors();
    canvas.style.cursor = "default";
  });

  $("resetView")?.addEventListener("click", fitCamera);

  $("toggleWireframe")?.addEventListener("click", () => {
    state.wireframe = !state.wireframe;
    updateFaceColors();
    $("toggleWireframe").textContent =
      state.wireframe ? "Solid view" : "Wireframe";
  });

  $("clearSelection")?.addEventListener("click", clearSelection);

  new ResizeObserver(resize).observe(viewport);
  resize();
  fitCamera();

  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }

  animate();

  state.updateFaceColors = updateFaceColors;
  state.fitCamera = fitCamera;
}

  if ($("modelInfo")) {
    $("modelInfo").innerHTML = `
      <div><strong>STEP model loaded</strong></div>
      <div>Faces: <strong>${geometryData.faces.length}</strong></div>
      <div>Drawing annotations: <strong>${state.annotations.length}</strong></div>
      <div>Review status: <strong>${reviewData.stale_decisions ? "Stale decisions detected" : "Ready"}</strong></div>
    `;
  }

  
function selectAnnotation(annotationId) {
  const annotation = state.annotations.find(
    item => item.annotation_id === annotationId
  );
  if (!annotation) return;

  state.selectedAnnotationId = annotationId;
  state.selectedFaceId = null;

  const saved = getSavedReview(annotation);

  state.draftFeatureIds = new Set(
    asArray(saved.selected_cad_feature_ids)
  );
  state.draftFaceIds = new Set(
    asArray(saved.selected_face_ids).map(Number)
  );
  state.reviewerNote = saved.reviewer_note || "";

  state.relatedAnnotationIds.clear();

  renderAnnotationList();
  renderDrawingHotspots();
  renderAnnotationInspector(annotation);
  state.updateFaceColors?.();

  $("headerStatus").textContent =
    `${annotationId} · ${annotation.category} · ${statusLabel(annotation)}`;
}

function selectFace(faceId) {
  if (!state.faceById.has(Number(faceId))) return;

  state.selectedFaceId = Number(faceId);

  if (state.selectedAnnotationId) {
    // A face clicked while reviewing an annotation is added to the draft.
    if (state.draftFaceIds.has(Number(faceId))) {
      state.draftFaceIds.delete(Number(faceId));
    } else {
      state.draftFaceIds.add(Number(faceId));
    }

    renderAnnotationInspector(getSelectedAnnotation());
  } else {
    renderFaceInspector(Number(faceId));
  }

  state.updateFaceColors?.();
}

function renderAnnotationInspector(annotation) {
  const saved = getSavedReview(annotation);
  const candidates = getCandidates(annotation);
  const candidateFaces = getCandidateFaces(annotation);

  const candidateHTML = candidates.length
    ? candidates.map(candidate => {
        const id = candidate.cad_feature_id;
        const checked = state.draftFeatureIds.has(id) ? "checked" : "";

        return `
          <label class="review-chip ${checked ? "selected" : "candidate"}">
            <input type="checkbox" data-feature-id="${escapeHTML(id)}" ${checked}>
            <span>
              ${escapeHTML(id)} · ${escapeHTML(candidate.cad_feature_type || "CAD feature")}
              <small>Rank ${display(candidate.rank)} · score ${display(candidate.heuristic_score)}</small>
            </span>
          </label>
        `;
      }).join("")
    : empty("No automatic CAD feature candidates. You can still select STEP faces manually.");

  const faceHTML = candidateFaces.length
    ? candidateFaces.map(id => `
        <button type="button"
          class="review-chip ${state.draftFaceIds.has(id) ? "selected" : "candidate"}"
          data-face-chip="${id}">
          Face ${id}
        </button>
      `).join("")
    : empty("No suggested faces. Click faces directly in the 3D model to add them.");

  const linked = asArray(annotation.linked_feature_ids);

  $("inspector").innerHTML = `
    ${section("Drawing annotation", `
      <div class="link-card">
        <div class="link-title">${escapeHTML(annotation.annotation_id)} · ${escapeHTML(annotation.category)}</div>
        <div class="link-description">${escapeHTML(annotation.value || annotation.description || "No recognized value")}</div>
      </div>
      ${row("Type", display(annotation.annotation_type))}
      ${row("Drawing view", display(annotation.view))}
      ${row("Normalized ID", display(annotation.normalized_id))}
      ${row("Recognition confidence", display(annotation.recognition_confidence))}
      ${row("Localization confidence", display(annotation.localization_confidence))}
      ${row("Linked 2D features", display(linked.join(", ")))}
    `)}
    ${section("Automatic CAD candidates", `
      <p class="review-help">These are algorithmic suggestions, not confirmed associations. Heuristic scores are not probabilities.</p>
      <div class="review-controls" id="candidateControls">${candidateHTML}</div>
    `)}
    ${section("Candidate STEP faces", `
      <p class="review-help">Select suggested faces here or click faces in the 3D model. You may also select a face not suggested by the algorithm.</p>
      <div class="review-controls" id="faceControls">${faceHTML}</div>
    `)}
    ${section("Review decision", `
      <div class="review-summary">
        <span>Saved status: <strong>${escapeHTML(saved.status || "unreviewed")}</strong></span>
        <span>Draft features: <strong id="draftFeatureCount">${state.draftFeatureIds.size}</strong></span>
        <span>Draft faces: <strong id="draftFaceCount">${state.draftFaceIds.size}</strong></span>
      </div>
      ${state.reviewData.stale_decisions
        ? `<p class="review-warning">Saved decisions belong to a different source drawing or STEP model. Saving is disabled until the source mismatch is resolved.</p>`
        : ""}
      <label for="reviewerNote">Reviewer note</label>
      <textarea id="reviewerNote" maxlength="4000" placeholder="Reason for this association, inspection notes, or ambiguity...">${escapeHTML(state.reviewerNote)}</textarea>
      <div class="review-actions">
        <button class="confirm" id="confirmReview" type="button">Confirm association</button>
        <button class="reject" id="rejectReview" type="button">Reject association</button>
        <button id="clearReview" type="button">Clear draft</button>
      </div>
      <p class="review-help">Confirm requires at least one selected CAD feature or STEP face. Reject records that the suggested association was reviewed and rejected.</p>
      <p class="review-help" id="saveMessage"></p>
    `)}
  `;

  $("candidateControls")?.querySelectorAll("[data-feature-id]").forEach(input => {
    input.addEventListener("change", () => {
      const id = input.dataset.featureId;
      if (input.checked) state.draftFeatureIds.add(id);
      else state.draftFeatureIds.delete(id);
      updateDraftCounts();
    });
  });

  $("faceControls")?.querySelectorAll("[data-face-chip]").forEach(button => {
    button.addEventListener("click", () => {
      const id = Number(button.dataset.faceChip);
      if (state.draftFaceIds.has(id)) state.draftFaceIds.delete(id);
      else state.draftFaceIds.add(id);
      renderAnnotationInspector(annotation);
      state.updateFaceColors?.();
    });
  });

  $("reviewerNote")?.addEventListener("input", event => {
    state.reviewerNote = event.target.value;
  });

  $("confirmReview")?.addEventListener("click", () => saveReview("confirmed"));
  $("rejectReview")?.addEventListener("click", () => saveReview("rejected"));
  $("clearReview")?.addEventListener("click", clearDraft);
}

function updateDraftCounts() {
  const featureCount = $("draftFeatureCount");
  const faceCount = $("draftFaceCount");
  if (featureCount) featureCount.textContent = state.draftFeatureIds.size;
  if (faceCount) faceCount.textContent = state.draftFaceIds.size;
  state.updateFaceColors?.();
}

function clearDraft() {
  state.draftFeatureIds.clear();
  state.draftFaceIds.clear();
  state.reviewerNote = "";

  const annotation = getSelectedAnnotation();
  if (annotation) renderAnnotationInspector(annotation);

  state.updateFaceColors?.();
}

async function saveReview(status) {
  if (state.saving) return;
  if (state.reviewData.stale_decisions) {
    alert("Review decisions cannot be saved because the source drawing or STEP model has changed.");
    return;
  }

  if (status === "confirmed" &&
      state.draftFeatureIds.size === 0 &&
      state.draftFaceIds.size === 0) {
    alert("Select at least one CAD feature or STEP face before confirming.");
    return;
  }

  const annotation = getSelectedAnnotation();
  if (!annotation) return;

  state.saving = true;

  const buttons = document.querySelectorAll(
    "#confirmReview, #rejectReview, #clearReview"
  );
  buttons.forEach(button => button.disabled = true);

  const message = $("saveMessage");
  if (message) message.textContent = "Saving review decision...";

  try {
    await postJSON("/api/review-decision", {
      annotation_id: annotation.annotation_id,
      status,
      selected_cad_feature_ids: [...state.draftFeatureIds],
      selected_face_ids: [...state.draftFaceIds],
      reviewer_note: state.reviewerNote
    });

    // Refresh from the server so the UI reflects the persisted decision.
    state.reviewData = await getJSON("/api/review-data");
    state.annotations = asArray(state.reviewData.annotations);

    const refreshed = state.annotations.find(
      item => item.annotation_id === annotation.annotation_id
    );

    renderAnnotationList();
    renderDrawingHotspots();
    updateSummary();

    if (refreshed) selectAnnotation(refreshed.annotation_id);

    const saveMessage = $("saveMessage");
    if (saveMessage) saveMessage.textContent = "Decision saved successfully.";
  } catch (error) {
    console.error(error);
    if (message) message.textContent = `Save failed: ${error.message}`;
    alert(`Could not save review decision:\n${error.message}`);
  } finally {
    state.saving = false;
    document.querySelectorAll(
      "#confirmReview, #rejectReview, #clearReview"
    ).forEach(button => button.disabled = false);
  }
}

function renderFaceInspector(faceId) {
  const face = state.faceById.get(faceId);
  if (!face) return;

  const linked = state.annotations.filter(annotation =>
    getCandidateFaces(annotation).includes(faceId) ||
    asArray(getSavedReview(annotation).selected_face_ids).map(Number).includes(faceId)
  );

  state.relatedAnnotationIds = new Set(
    linked.map(annotation => annotation.annotation_id)
  );

  $("inspector").innerHTML = `
    ${section("Selected STEP face", `
      <div class="link-card">
        <div class="link-title">Face ${faceId}</div>
        <div class="link-description">${display(face.surface_type)} surface</div>
      </div>
      ${row("Surface type", display(face.surface_type))}
      ${row("Area", display(face.area))}
      ${row("Centroid", display(face.centroid))}
      ${row("Orientation", display(face.orientation))}
      ${row("Boundary loops", display(face.boundary_loop_count))}
      ${row("Edge count", display(face.edge_count))}
    `)}
    ${section("Related drawing annotations", linked.length
      ? linked.map(annotation => `
          <button type="button" class="feature-item"
            data-related-annotation="${escapeHTML(annotation.annotation_id)}">
            <strong>${escapeHTML(annotation.annotation_id)}</strong>
            <div class="feature-sub">${escapeHTML(annotation.value || annotation.category)}</div>
            <span class="status">${escapeHTML(statusLabel(annotation))}</span>
          </button>
        `).join("")
      : empty("No current candidate or saved review association references this face."))}
    <p class="review-help">Choose a related annotation to inspect or edit its association.</p>
  `;

  $("inspector").querySelectorAll("[data-related-annotation]").forEach(button => {
    button.addEventListener("click", () =>
      selectAnnotation(button.dataset.relatedAnnotation)
    );
  });

  updateHotspotHighlights();
}

function clearSelection() {
  state.selectedAnnotationId = null;
  state.selectedFaceId = null;
  state.hoveredFaceId = null;
  state.relatedAnnotationIds.clear();
  state.draftFeatureIds.clear();
  state.draftFaceIds.clear();

  $("inspector").innerHTML =
    `<div class="empty-state">Select a drawing annotation or STEP face to inspect its association.</div>`;

  renderAnnotationList();
  updateHotspotHighlights();
  state.updateFaceColors?.();

  $("headerStatus").textContent = "Selection cleared";
}

async function main() {
  prepareLayout();

  const reviewData = await getJSON("/api/review-data");
  const meshData = await getJSON("../outputs/3d/face_mesh.json");
  const geometryData = await getJSON("../outputs/3d/3d_geometry.json");

  if (!Array.isArray(reviewData.annotations)) {
    throw new Error("The review API response does not contain an annotations array.");
  }

  if (!Array.isArray(meshData.faces) || !meshData.faces.length) {
    throw new Error("face_mesh.json has no face meshes.");
  }

  if (!Array.isArray(geometryData.faces)) {
    throw new Error("3d_geometry.json has no faces array.");
  }

  state.reviewData = reviewData;
  state.annotations = reviewData.annotations;

  if (reviewData.stale_decisions) {
    console.warn("Saved review decisions are stale for the current source files.");
  }

  setupThreeScene(meshData, geometryData);
  renderAnnotationList();
  renderDrawingHotspots();
  updateSummary();

  $("inspector").innerHTML =
    `<div class="empty-state">Select a drawing annotation or STEP face to begin reviewing associations.</div>`;

  $("loading").style.display = "none";

  console.log("Annotation-first PMI review viewer initialized", {
    annotations: state.annotations.length,
    faces: state.faceMeshes.size,
    staleDecisions: reviewData.stale_decisions
  });
}

main().catch(showError);

