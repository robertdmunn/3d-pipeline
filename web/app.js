// web/app.js — 3d-pipeline rigged-asset viewer.
// Loads one of assets/rigged/*.glb from web/manifest.json, plays its clips
// (bake_clips naming: Idle/Walk/Run/Serve/Backhand/Forehand/Lob/Ready),
// orbit with left-drag + wheel zoom.
import * as THREE from "three";
import { GLTFLoader } from "./vendor/GLTFLoader.module.min.js";
import { SkeletonHelper } from "three";

const stage = document.getElementById("stage");
const statusEl = document.getElementById("status");
const assetSelect = document.getElementById("asset-select");
const clipList = document.getElementById("clip-list");
const meta = document.getElementById("meta");
const btnPlay = document.getElementById("btn-play");
const btnReset = document.getElementById("btn-reset");
const contractsEl = document.getElementById("contracts");
const btnPlane = document.getElementById("btn-plane");
const btnBones = document.getElementById("btn-bones");

let scene, camera, renderer, mixer, clock, object, ground, gridLight;
let boneHelper = null;      // SkeletonHelper for the loaded rig
let bonesVisible = false;   // bones overlay toggle state
let clips = [];      // { name, clip }
let currentClip = null;
let playing = true;
let currentAsset = null;

// ── diagnostics state ─────────────────────────────────────────────────────
let contracts = null;        // loaded .contracts.json for current asset
let planePulseT = 0;
let findingMarkers = [];     // {mesh, bone} markers attached to the rig
let selectedFinding = null;  // {clip, rule, frame, bones, status}
let contactPlane = null;     // translucent ground plane (reference contact)
let planeVisible = true;

// ── mount (window-resize aware) ───────────────────────────────────────────
function setup() {
	scene = new THREE.Scene();
	scene.background = new THREE.Color(0x0d1117);
	scene.fog = new THREE.Fog(0x0d1117, 8, 22);

	camera = new THREE.PerspectiveCamera(40, 1, 0.05, 60);
	camera.position.set(0.9, 1.55, 2.3);

	renderer = new THREE.WebGLRenderer({ antialias: true });
	renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = THREE.PCFSoftShadowMap;
	stage.appendChild(renderer.domElement);

	const hemi = new THREE.HemisphereLight(0xdfe6ee, 0x10131a, 0.85);
	scene.add(hemi);
	const key = new THREE.DirectionalLight(0xffffff, 2.4);
	key.position.set(1.8, 3.2, 2.4);
	key.castShadow = true;
	key.shadow.mapSize.set(1024, 1024);
	key.shadow.camera.left = -3; key.shadow.camera.right = 3;
	key.shadow.camera.top = 3; key.shadow.camera.bottom = -2; key.shadow.camera.far = 12;
	scene.add(key);

	ground = new THREE.Mesh(
		new THREE.CircleGeometry(3.4, 48),
		new THREE.MeshStandardMaterial({ color: 0x161b22, roughness: 0.95 })
	);
	ground.rotation.x = -Math.PI / 2;
	ground.receiveShadow = true;
	scene.add(ground);

	// ── reference contact plane (diagnostics) ─────────────────────────────
	// Translucent green plane on the floor + border + center cross. This is
	// the plane toe_drop / contact_ratio measure against; foot height above it
	// reads at a glance. Toggled via the "contact plane" button.
	contactPlane = new THREE.Group();
	const plane = new THREE.Mesh(
		new THREE.PlaneGeometry(2.6, 2.6),
		new THREE.MeshBasicMaterial({ color: 0x3fb950, transparent: true, opacity: 0.10, side: THREE.DoubleSide, depthWrite: false })
	);
	plane.rotation.x = -Math.PI / 2;
	plane.position.y = 0.001;
	const planeEdge = new THREE.LineSegments(
		new THREE.EdgesGeometry(new THREE.PlaneGeometry(2.6, 2.6)),
		new THREE.LineBasicMaterial({ color: 0x3fb950, transparent: true, opacity: 0.55 })
	);
	planeEdge.rotation.x = -Math.PI / 2;
	planeEdge.position.y = 0.001;
	const crossMat = new THREE.LineBasicMaterial({ color: 0x3fb950, transparent: true, opacity: 0.35 });
	const crossGeo = new THREE.BufferGeometry().setFromPoints([
		new THREE.Vector3(-1.3, 0.001, 0), new THREE.Vector3(1.3, 0.001, 0),
		new THREE.Vector3(0, 0.001, -1.3), new THREE.Vector3(0, 0.001, 1.3),
	]);
	contactPlane.add(plane, planeEdge, new THREE.LineSegments(crossGeo, crossMat));
	scene.add(contactPlane);

	clock = new THREE.Clock();
	bindOrbit();
	window.addEventListener("resize", resize);
	resize();
	renderer.setAnimationLoop(tick);
}

function resize() {
	const w = stage.clientWidth || 800, h = stage.clientHeight || 600;
	renderer.setSize(w, h);
	camera.aspect = w / h;
	camera.updateProjectionMatrix();
}

function tick() {
	const dt = Math.min(clock.getDelta(), 0.1);
	planePulseT += dt;
	if (planeVisible && contactPlane) {
		const s = 1.0 + Math.sin(planePulseT * 2.2) * 0.012;
		contactPlane.scale.set(s, 1, s);
	}
	if (mixer) {
		mixer.update(dt);
		const entry = currentClip ? clips.find((c) => c.name === currentClip) : null;
		if (entry && entry.clip.duration > 0 && mixer.time > entry.clip.duration) {
			// loop by design (setLoop(LoopRepeat)); only snap a stray time forward
			mixer.time = 0;
		}
	}
	if (handEdit) updateHandlePositions();
	renderer.render(scene, camera);
}

// ── tab visibility: keep playback alive and avoid a giant delta jump ────────
window.addEventListener("visibilitychange", () => {
	if (document.hidden) return;
	// reset the clock base so the first tick after resume gets a small delta
	clock.getDelta();
	if (playing && mixer && currentClip) {
		const entry = clips.find((c) => c.name === currentClip);
		if (entry) {
			const action = mixer.clipAction(entry.clip);
			if (action.paused) action.play();
		}
	}
});

// ── orbit (hand-rolled; no deps) ─────────────────────────────────────────
let target = new THREE.Vector3(0, 0.85, 0), yaw = Math.PI / 2, pitch = 0.18, radius = 2.6;
function updateCamera() {
	camera.position.set(
		target.x + radius * Math.sin(yaw) * Math.cos(pitch),
		target.y + radius * Math.sin(pitch),
		target.z + radius * Math.cos(yaw) * Math.cos(pitch),
	);
	camera.lookAt(target);
	camera.updateMatrixWorld(true);
}
function bindOrbit() {
	const canvas = renderer.domElement;
	let dragging = false, px = 0, py = 0;
	canvas.addEventListener("pointerdown", (e) => {
		if (handEdit && handlePointerDown(e)) { e.preventDefault(); return; }
		dragging = true; px = e.clientX; py = e.clientY; canvas.setPointerCapture(e.pointerId);
	});
	canvas.addEventListener("pointermove", (e) => {
		if (handleDrag) { handlePointerMove(e); return; }
		if (!dragging) return;
		yaw -= (e.clientX - px) * 0.008;
		pitch = Math.min(Math.PI / 2 - 0.1, Math.max(-0.1, pitch + (e.clientY - py) * 0.008));
		px = e.clientX; py = e.clientY;
		updateCamera();
	});
	canvas.addEventListener("pointerup", () => {
		if (handleDrag) { handlePointerUp(); return; }
		dragging = false;
	});
	canvas.addEventListener("wheel", (e) => {
		e.preventDefault();
		radius = Math.max(0.04, Math.min(8.0, radius * (e.deltaY > 0 ? 1.1 : 0.9)));
		updateCamera();
	}, { passive: false });
	updateCamera();
}

// ── hand bone editor ──────────────────────────────────────────────────────
// Drag a joint sphere to move a finger bone (and its descendants); shift-drag
// rolls it about its own axis. Edits are exported as JSON for the pipeline's
// apply_bone_edits.py, which bakes them back into a canonical GLB.
const btnHandL = document.getElementById("btn-hand-l");
const btnHandR = document.getElementById("btn-hand-r");
const btnHandMode = document.getElementById("btn-hand-mode");
const btnSkinMode = document.getElementById("btn-skin-mode");
const btnHandEdit = document.getElementById("btn-hand-edit");
const btnHandReset = document.getElementById("btn-hand-reset");
const btnHandExport = document.getElementById("btn-hand-export");
let handEdit = false;
// "bone": drag the bone's own head (the attachment moves with it).
// "joint": pin the head/attachment and move only the distal joint (tail).
let pinMode = false;
// "follow": dragging a bone deforms the mesh (normal skinning).
// "bones only": also rewrite inverse bind matrices so the mesh stays put.
let boneOnlyMode = false;
let activeSkeleton = null;
let boneBindRest = [];
// Per-bone bind offset G = boneWorld * originalInverseBind, captured when
// bones-only mode engages. The viewer centers the model by offsetting the
// scene root, so boneWorld * originalInverse is identity + that offset, NOT
// identity; rebaking inverseBind as pure boneWorld^-1 shifts the whole mesh
// by the offset (~5 cm). skin = boneWorld * (boneWorld^-1 * G) = G keeps the
// mesh exactly where it was, for any bone motion.
let bindOffsetG = [];
let handHandles = [];       // {mesh, bone, rollDelta}
let handleDrag = null;      // active pointer drag
const handEdits = new Map(); // bone name -> edit record
const boneRest = new Map();   // bone name -> {position, quaternion} captured at load
function resetToRest() {
	// All bone editing starts from the captured glTF rest. Stopping an action
	// alone leaves bones in their last posed frame, which would poison both
	// recordEdit() and syncBindMatrices().
	if (mixer) { mixer.stopAllAction(); playing = false; btnPlay.textContent = "▶"; }
	if (!object) return;
	object.traverse((o) => {
		if (!o.isBone) return;
		const r = boneRest.get(o.name);
		if (r) {
			o.position.copy(r.position);
			o.quaternion.copy(r.quaternion);
			o.scale.copy(r.scale);
		}
	});
	object.updateMatrixWorld(true);
	restoreBindMatrices();
	if (handEdit) updateHandlePositions();
}

function captureBoneRest() {
	boneRest.clear();
	if (!object) return;
	object.traverse((o) => {
		if (o.isBone) boneRest.set(o.name, {
			position: o.position.clone(),
			quaternion: o.quaternion.clone(),
			scale: o.scale.clone(),
		});
	});
}
function restoreBoneRest() {
	for (const h of handHandles) {
		const rest = boneRest.get(h.bone.name);
		if (!rest) continue;
		h.bone.position.copy(rest.position);
		h.bone.quaternion.copy(rest.quaternion);
		h.bone.scale.copy(rest.scale);
		h.rollDelta = 0;
	}
	handEdits.clear();
	btnHandExport.disabled = true;
	if (btnHandReset) btnHandReset.disabled = true;
	restoreBindMatrices();
	updateHandlePositions();
	statusEl.textContent = "restored rest transforms";
}

function findBone(name) {
	if (!object) return null;
	let found = null;
	object.traverse((o) => { if (!found && o.isBone && o.name === name) found = o; });
	return found;
}

function focusHand(side) {
	if (!object) return;
	// Freeze the rig at its captured rest pose first; otherwise the target is
	// wherever an animation clip happened to put the hand this frame, and the
	// camera ends up pointing at empty space once editing stops playback.
	resetToRest();
	const bone = findBone(`${side}Hand`);
	if (!bone) { statusEl.textContent = `no ${side}Hand bone in this asset`; return; }
	const p = bone.getWorldPosition(new THREE.Vector3());
	target.copy(p);
	radius = 0.26;
	yaw = side === "Left" ? 0.85 : -0.85;
	pitch = 0.22;
	updateCamera();
	statusEl.textContent = `focused ${side} hand — turn on hand edit to move joints`;
}

function clearHandles() {
	for (const h of handHandles) {
		scene.remove(h.mesh);
		h.mesh.geometry.dispose();
		h.mesh.material.dispose();
	}
	handHandles = [];
	handleDrag = null;
}

function buildHandles() {
	clearHandles();
	if (!object) return;
	object.traverse((o) => {
		if (!o.isBone) return;
		const nm = o.name.split(":").pop();
		const finger = /^(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)\d$/.test(nm);
		const wrist = nm === "LeftHand" || nm === "RightHand";
		if (!finger && !wrist) return;
		const mesh = new THREE.Mesh(
			new THREE.SphereGeometry(wrist ? 0.008 : 0.0055, 12, 8),
			new THREE.MeshBasicMaterial({ color: wrist ? 0x58a6ff : 0xd29922,
				depthTest: false, transparent: true, opacity: 0.92 })
		);
		mesh.renderOrder = 999;
		mesh.userData.boneName = o.name;
		scene.add(mesh);
		handHandles.push({ mesh, bone: o, rollDelta: 0 });
	});
	updateHandlePositions();
}

function boneLength(bone) {
	// glTF bones have no explicit tail: use the first child's local offset, or
	// a short fallback for leaf phalanges.
	for (const c of bone.children) {
		if (c.isBone) return Math.max(0.004, c.position.length());
	}
	return 0.02;
}

function handleWorldPos(bone, out) {
	if (!pinMode) return bone.getWorldPosition(out);
	bone.updateWorldMatrix(true, false);
	return out.copy(bone.localToWorld(new THREE.Vector3(0, boneLength(bone), 0)));
}

function updateHandlePositions() {
	for (const h of handHandles) {
		handleWorldPos(h.bone, h.mesh.position);
		// Raycasts read matrixWorld, not position. With a throttled/background
		// render loop the renderer may not have refreshed it yet.
		h.mesh.updateMatrixWorld(true);
	}
}

function pointerNdc(e) {
	const rect = renderer.domElement.getBoundingClientRect();
	return new THREE.Vector2(
		((e.clientX - rect.left) / rect.width) * 2 - 1,
		-((e.clientY - rect.top) / rect.height) * 2 + 1
	);
}

function handlePointerDown(e) {
	if (!handHandles.length) return false;
	const ray = new THREE.Raycaster();
	ray.setFromCamera(pointerNdc(e), camera);
	const hits = ray.intersectObjects(handHandles.map((h) => h.mesh), false);
	if (!hits.length) return false;
	const h = handHandles.find((x) => x.mesh === hits[0].object);
	if (!h) return false;
	h.bone.updateWorldMatrix(true, false);
	const head = handleWorldPos(h.bone, new THREE.Vector3());
	const normal = camera.getWorldDirection(new THREE.Vector3()).negate();
	const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, head);
	const hit = new THREE.Vector3();
	if (!ray.ray.intersectPlane(plane, hit)) return false;
	handleDrag = { h, plane, offset: head.clone().sub(hit), lastX: e.clientX };
	try { renderer.domElement.setPointerCapture(e.pointerId); } catch (_) { /* synthetic test events */ }
	if (mixer) { mixer.stopAllAction(); playing = false; btnPlay.textContent = "▶"; }
	statusEl.textContent = `editing ${h.bone.name}`;
	return true;
}

function handlePointerMove(e) {
	if (!handleDrag) return;
	const { h, plane, offset } = handleDrag;
	const ray = new THREE.Raycaster();
	ray.setFromCamera(pointerNdc(e), camera);
	const hit = new THREE.Vector3();
	if (!ray.ray.intersectPlane(plane, hit)) return;
	const world = hit.add(offset);
	if (e.shiftKey) {
		const dx = e.clientX - handleDrag.lastX;
		h.rollDelta += dx * 0.02;
		h.bone.rotateY(dx * 0.02);   // a glTF bone's local +Y runs down the bone
		handleDrag.lastX = e.clientX;
	} else if (pinMode) {
		// Pin the bone's head (its attachment) and swing/stretch the bone so
		// its distal joint lands on the cursor. Children inherit the change.
		const b = h.bone;
		b.updateWorldMatrix(true, false);
		const base = b.getWorldPosition(new THREE.Vector3());
		const tip = handleWorldPos(b, new THREE.Vector3());
		const d0 = tip.clone().sub(base);
		const L0 = d0.length();
		const d1 = world.clone().sub(base);
		const L1 = d1.length();
		if (L0 > 1e-6 && L1 > 1e-6) {
			const qWorld = new THREE.Quaternion().setFromUnitVectors(
				d0.clone().normalize(), d1.clone().normalize());
			const pq = b.parent.getWorldQuaternion(new THREE.Quaternion());
			const qLocal = pq.clone().invert().multiply(qWorld).multiply(pq);
			b.quaternion.copy(qLocal.multiply(b.quaternion));
			const rest = boneRest.get(b.name);
			const baseScale = rest ? rest.scale.y : 1;
			b.scale.y = Math.max(0.05 * baseScale,
				Math.min(20 * baseScale, b.scale.y * (L1 / L0)));
		}
	} else {
		h.bone.parent.updateWorldMatrix(true, false);
		h.bone.position.copy(h.bone.parent.worldToLocal(world));
	}
	h.bone.updateWorldMatrix(true, true);
	if (boneOnlyMode) syncBindMatrices();
	updateHandlePositions();
	recordEdit(h);
}

function handlePointerUp() { handleDrag = null; }

function recordEdit(h) {
	const b = h.bone;
	const head = handleWorldPos(b, new THREE.Vector3());
	const rest = boneRest.get(b.name);
	handEdits.set(b.name, {
		position: [b.position.x, b.position.y, b.position.z],
		quaternion: [b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w],
		scale: [b.scale.x, b.scale.y, b.scale.z],
		restPosition: rest ? [rest.position.x, rest.position.y, rest.position.z] : null,
		restQuaternion: rest ? [rest.quaternion.x, rest.quaternion.y, rest.quaternion.z, rest.quaternion.w] : null,
		restScale: rest ? [rest.scale.x, rest.scale.y, rest.scale.z] : null,
		worldHead: [head.x, head.y, head.z],
		rollDelta: h.rollDelta,
	});
	btnHandExport.disabled = false;
	if (btnHandReset) btnHandReset.disabled = false;
}

function syncBindMatrices() {
	if (!activeSkeleton || !bindOffsetG.length) return;
	// skin = boneWorld * inverseBind. Keeping inverseBind = boneWorld^-1 * G
	// (G captured at toggle time) makes skin = G, so vertices hold their
	// bind-space position while the bones move relative to the mesh.
	activeSkeleton.bones.forEach((b, i) => {
		if (!bindOffsetG[i]) return;
		b.updateWorldMatrix(true, false);
		const inv = new THREE.Matrix4().copy(b.matrixWorld).invert();
		activeSkeleton.boneInverses[i].copy(inv.multiply(bindOffsetG[i]));
	});
}

function restoreBindMatrices() {
	if (!activeSkeleton) return;
	boneBindRest.forEach((m, i) => activeSkeleton.boneInverses[i].copy(m));
}

function toggleSkinMode() {
	boneOnlyMode = !boneOnlyMode;
	// Critically: normalise to rest BEFORE reading bone world matrices for the
	// bind-matrix rewrite. Reading an animated pose here is what shifted the
	// whole mesh and made exported edits land outside it after baking.
	resetToRest();
	btnSkinMode.textContent = boneOnlyMode ? "skin: bones only" : "skin: mesh follows";
	btnSkinMode.classList.toggle("on", boneOnlyMode);
	statusEl.textContent = boneOnlyMode
		? "bones-only: mesh stays put, bones move relative to it"
		: "mesh follows bones (normal skinning)";
	if (boneOnlyMode) {
		// Capture each bone's bind offset G = boneWorld * originalInverseBind
		// (identity + the viewer's root-centering offset). Reused by every
		// syncBindMatrices() during drags so the offset never accumulates.
		activeSkeleton.bones.forEach((b, i) => {
			b.updateWorldMatrix(true, false);
			bindOffsetG[i] = new THREE.Matrix4().multiplyMatrices(
				b.matrixWorld, boneBindRest[i]);
		});
		syncBindMatrices();
	} else {
		bindOffsetG = [];
		restoreBindMatrices();
	}
}

function toggleHandMode() {
	pinMode = !pinMode;
	btnHandMode.textContent = pinMode ? "move: joint (pin base)" : "move: whole bone";
	btnHandMode.classList.toggle("on", pinMode);
	if (handEdit) updateHandlePositions();
	statusEl.textContent = pinMode
		? "joint mode: attachment stays put, drag the distal joint"
		: "bone mode: drag the bone's attachment point";
}

function toggleHandEdit() {
	handEdit = !handEdit;
	if (handEdit) {
		resetToRest();
		buildHandles();
		if (mixer) { mixer.stopAllAction(); playing = false; btnPlay.textContent = "▶"; }
	} else {
		clearHandles();
	}
	btnHandEdit.textContent = handEdit ? "hand edit: on" : "hand edit: off";
	btnHandEdit.classList.toggle("on", handEdit);
	statusEl.textContent = handEdit ? "hand edit: drag joints, shift-drag to roll" : "hand edit off";
}

function exportHandEdits() {
	if (!handEdits.size) return;
	const payload = {
		format: "3d-pipeline-bone-edits-v1",
		asset: currentAsset ? currentAsset.name : null,
		bones: Object.fromEntries(handEdits),
	};
	const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
	const url = URL.createObjectURL(blob);
	const a = document.createElement("a");
	a.href = url;
	a.download = "bone-edits.json";
	a.click();
	URL.revokeObjectURL(url);
	statusEl.textContent = `exported ${handEdits.size} bone edits -> bone-edits.json`;
}

// ── clips ─────────────────────────────────────────────────────────────────
function setClip(clipName) {
	if (!mixer) return;
	const entry = clips.find((c) => c.name === clipName);
	if (!entry) return;
	clearFindingMarkers();
	selectedFinding = null;
	renderFindings();
	if (currentClip) { mixer.stopAllAction(); }
	const action = mixer.clipAction(entry.clip);
	action.setLoop(THREE.LoopRepeat, Infinity);
	action.play();
	action.setEffectiveTimeScale(1);
	currentClip = clipName;
	btnPlay.textContent = "⏸";
	playing = true;
	renderClips();
	showMarkersForClip(clipName);
}

function playPause() {
	if (!currentClip || !mixer) return;
	playing = !playing;
	if (playing) {
		const entry = clips.find((c) => c.name === currentClip);
		if (entry) mixer.clipAction(entry.clip).play();
		btnPlay.textContent = "⏸";
	} else {
		mixer.stopAllAction();
		btnPlay.textContent = "▶";
	}
}
function reset() {
	if (!mixer) return;
	mixer.stopAllAction();
	if (currentClip) {
		const entry = clips.find((c) => c.name === currentClip);
		if (entry) mixer.clipAction(entry.clip).play();
	}
	mixer.time = 0;
	playing = true;
	btnPlay.textContent = "⏸";
}

function renderClips() {
	clipList.innerHTML = "";
	for (const c of clips) {
		const b = document.createElement("button");
		b.textContent = c.name;
		b.className = currentClip === c.name ? "active" : "";
		b.addEventListener("click", () => setClip(c.name));
		clipList.appendChild(b);
	}
}

function updateMeta() {
	meta.innerHTML = currentAsset
		? `<span class="name">${escapeHtml(currentAsset.name)}</span><br>${clips.map((c) => c.clip.duration.toFixed(2) + "s").join(" · ") || "no clips"}`
		: "";
}

function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m])); }

// ── asset loading ─────────────────────────────────────────────────────────
async function loadAsset(asset) {
	statusEl.textContent = `loading ${asset.name}…`;
	clipList.innerHTML = "";
	meta.innerHTML = "";
	currentClip = null;
	currentAsset = asset;
	// a new rig invalidates both the handles and any pending edits
	if (handEdit || handHandles.length) {
		handEdit = false;
		clearHandles();
		handEdits.clear();
		btnHandExport.disabled = true;
		if (btnHandReset) btnHandReset.disabled = true;
		if (btnHandEdit) {
			btnHandEdit.textContent = "hand edit: off";
			btnHandEdit.classList.remove("on");
		}
	}
	if (object) {
		// remove old asset (tracked object, not render-stage objects)
		scene.remove(object);
		object = null;
	}
	if (boneHelper) {
		if (boneHelper.parent) boneHelper.parent.remove(boneHelper);
		boneHelper.geometry.dispose();
		boneHelper.material.dispose();
		boneHelper = null;
	}
	if (mixer) { mixer.stopAllAction(); mixer = null; }
	let gltf;
	try {
		gltf = await new GLTFLoader().loadAsync(asset.url);
	} catch (e) {
		meta.innerHTML = `<div style="color:#f66"><strong>loader error:</strong> ${escapeHtml(e.stack || e.message || String(e))}</div>`;
		throw e;
	}
	if (!gltf.scene) {
		statusEl.textContent = "error: no scene in gltf (" + (gltf.scene === undefined ? "undefined" : gltf.scene) + ")";
		meta.innerHTML = "";
		return;
	}
	object = gltf.scene;
	object.traverse((o) => {
		if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; }
		o.userData = Object.assign(o.userData || {}, { asset: true });
	});
	// center on XZ at ground, origin at feet
	const box = new THREE.Box3().setFromObject(object);
	const size = new THREE.Vector3(); box.getSize(size);
	object.position.x = -(box.min.x + box.max.x) / 2;
	object.position.z = -(box.min.z + box.max.z) / 2;
	object.position.y = -box.min.y;
	scene.add(object);
	captureBoneRest();
	// bones overlay: attach a SkeletonHelper to the SkinnedMesh (if any)
	// find a SkinnedMesh just to know a skeleton exists; the helper itself
	// must be built from the scene root so it can see the bone hierarchy
	// (the skeleton's bones live under the armature, not under the mesh).
	const skinned = (() => {
		let found = null;
		object.traverse((o) => { if (!found && o.isSkinnedMesh) found = o; });
		return found;
	})();
	if (skinned && skinned.skeleton && skinned.skeleton.bones && skinned.skeleton.bones.length) {
		activeSkeleton = skinned.skeleton;
		boneBindRest = activeSkeleton.boneInverses.map((m) => m.clone());
		bindOffsetG = [];
		boneOnlyMode = false;
		if (btnSkinMode) {
			btnSkinMode.textContent = "skin: mesh follows";
			btnSkinMode.classList.remove("on");
		}
		boneHelper = new SkeletonHelper(object);
		boneHelper.visible = bonesVisible;
		scene.add(boneHelper);
		if (bonesVisible && boneHelper.updateMatrixWorld) boneHelper.updateMatrixWorld();
	} else {
		boneHelper = null;
		activeSkeleton = null;
		boneBindRest = [];
		bindOffsetG = [];
	}
	clips = (gltf.animations || []).map((clip) => ({ name: clip.name, clip }));
	if (clips.length) {
		mixer = new THREE.AnimationMixer(object);
		setClip(clips[0].name);
	} else {
		statusEl.textContent = `${asset.name} — no clips`;
		btnPlay.textContent = "▶";
		playing = false;
	}
	updateMeta();
	statusEl.textContent = `${asset.name}${clips.length ? ` — ${clips.length} clips` : " — no clips"}`;
	// diagnostics: load findings report + refresh panel/markers
	clearFindingMarkers();
	selectedFinding = null;
	contracts = null;
	if (asset.contracts) {
		try {
			contracts = await fetch(asset.contracts).then((r) => r.json());
		} catch (e) { contracts = null; }
	}
	renderFindings();
	if (currentClip) showMarkersForClip(currentClip);
}

// ── diagnostics: findings panel, bone markers, contact plane ────────────────
const MARKER_COLORS = { fail: 0xff4d4f, warn: 0xe3b341 };

function clearFindingMarkers() {
	for (const m of findingMarkers) {
		if (m.mesh.parent) m.mesh.parent.remove(m.mesh);
		m.mesh.geometry.dispose();
		m.mesh.material.dispose();
	}
	findingMarkers = [];
}

function boneObject(boneName) {
	if (!object) return null;
	return object.getObjectByName(boneName) || null;
}

function markerFor(finding, { dim = false } = {}) {
	const color = MARKER_COLORS[finding.status] || 0xff4d4f;
	for (const boneName of (finding.bones || [])) {
		const o = boneObject(boneName);
		if (!o) continue;
		const m = new THREE.Mesh(
			new THREE.SphereGeometry(dim ? 0.032 : 0.05, 10, 10),
			new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity: dim ? 0.35 : 0.95 })
		);
		m.renderOrder = dim ? 998 : 999;
		o.add(m);
		findingMarkers.push({ mesh: m, bone: boneName, finding: finding });
	}
}

function showMarkersForClip(clipName) {
	clearFindingMarkers();
	if (!contracts || !currentClip) return;
	const clip = contracts.clips.find((c) => c.clip.split("_")[0] === clipName);
	if (!clip) return;
	const sel = selectedFinding;
	const findings = clip.findings.filter((f) => f.status === "fail" || f.status === "warn");
	for (const f of findings) {
		const emphasized = sel && sel.clip === clip.clip && sel.rule === f.rule;
		const isOtherSel = sel && !emphasized;
		// show fail/warn markers with the selected one emphasized
		markerFor(f, { dim: isOtherSel });
	}
}

function renderFindings() {
	if (!contractsEl) return;
	if (!contracts) {
		contractsEl.innerHTML = `<div class="contracts-empty">No contract report for this asset.</div>`;
		return;
	}
	const arch = contracts.rig_archetype || {};
	const archLabel = arch.archetype ? arch.archetype : "—";
	const archReason = arch.reason ? ` — ${escapeHtml(arch.reason)}` : "";
	let failCount = 0, warnCount = 0;
	for (const c of contracts.clips) for (const f of c.findings) {
		if (f.status === "fail") failCount++;
		else if (f.status === "warn") warnCount++;
	}
	let html = `<div class="contracts-head"><span class="archetype-badge">rig: ${escapeHtml(archLabel)}</span><span class="contracts-counts">${failCount} fail · ${warnCount} warn</span></div>`;
	if (archReason) html += `<div class="contracts-arch-reason">${archReason}</div>`;
	const seen = new Set();
	for (const clip of contracts.clips) {
		const cn = clip.clip.split("_")[0];
		if (seen.has(cn)) continue;
		seen.add(cn);
		const findings = clip.findings.filter((f) => f.status === "fail" || f.status === "warn");
		if (!findings.length) continue;
		const isActive = currentClip === cn;
		html += `<div class="contracts-clip ${isActive ? "active" : ""}"><div class="contracts-clip-title">${escapeHtml(cn)}</div>`;
		for (const f of findings) {
			const sel = selectedFinding && selectedFinding.clip === clip.clip && selectedFinding.rule === f.rule;
			const bones = (f.bones || []).slice(0, 4).join(" ");
			html += `<button class="finding-chip ${f.status}${sel ? " selected" : ""}" data-clip="${escapeHtml(clip.clip)}" data-rule="${escapeHtml(f.rule)}" data-frame="${f.frame != null ? f.frame : ""}"><span class="finding-status">${f.status}</span><span class="finding-rule">${escapeHtml(f.rule)}</span>${bones ? `<span class="finding-bones">${escapeHtml(bones)}</span>` : ""}${f.frame != null ? `<span class="finding-frame">@f${escapeHtml(String(f.frame))}</span>` : ""}</button>`;
		}
		html += `</div>`;
	}
	contractsEl.innerHTML = html;
	for (const chip of contractsEl.querySelectorAll(".finding-chip")) {
		chip.addEventListener("click", () => {
			const clipRef = chip.dataset.clip;
			const rule = chip.dataset.rule;
			const frame = chip.dataset.frame ? parseInt(chip.dataset.frame, 10) : null;
			const cn = clipRef.split("_")[0];
			clearFindingMarkers();
			selectedFinding = { clip: clipRef, rule, frame };
			// select the clip — setClip clears selection state, so re-set it after
			setClip(cn);
			selectedFinding = { clip: clipRef, rule, frame };
			showMarkersForClip(cn);
			renderFindings();
			if (frame != null && mixer) {
				const entry = clips.find((c) => c.name === cn);
				if (entry) {
					playing = false;
					btnPlay.textContent = "▶";
					const dur = entry.clip.duration;
					const t = Math.max(0, Math.min((frame - 1) / 24, Math.max(0, dur - 0.05)));
					mixer.time = t;
				}
			}
		});
	}
}

function syncPlaneButton() {
	if (btnPlane) btnPlane.textContent = planeVisible ? "contact plane: on" : "contact plane: off";
}

function syncBonesButton() {
	if (!btnBones) return;
	btnBones.textContent = bonesVisible ? "bones: on" : "bones: off";
	btnBones.classList.toggle("on", bonesVisible);
}

function toggleBones() {
	bonesVisible = !bonesVisible;
	if (boneHelper) boneHelper.visible = bonesVisible;
	syncBonesButton();
}

function togglePlane() {
	planeVisible = !planeVisible;
	if (contactPlane) contactPlane.visible = planeVisible;
	syncPlaneButton();
}

// ── debug hook (tests) ──────────────────────────────────────────────────────
window.__viewer = {
	get markers() { return findingMarkers.length; },
	get contractsCount() { return contracts ? contracts.clips.length : 0; },
	get currentClipName() { return currentClip; },
	get objectName() { return object && object.name; },
	get planeVisible() { return planeVisible; },
	get bonesVisible() { return bonesVisible; },
	get boneHelper() { return boneHelper; },
	get object() { return object; },
	get handEdit() { return handEdit; },
	get pinMode() { return pinMode; },
	get boneOnlyMode() { return boneOnlyMode; },
	get handleCount() { return handHandles.length; },
	get editCount() { return handEdits.size; },
	focusHand, toggleHandEdit, toggleHandMode, toggleSkinMode, exportHandEdits, restoreBoneRest,
	getRestHead(name) {
		const r = boneRest.get(name);
		return r ? [r.position.x, r.position.y, r.position.z] : null;
	},
	getRestLocal(name) {
		const r = boneRest.get(name);
		return r ? { position: [r.position.x, r.position.y, r.position.z],
			quaternion: [r.quaternion.x, r.quaternion.y, r.quaternion.z, r.quaternion.w] } : null;
	},
	getHandleScreen() {
		const rect = renderer.domElement.getBoundingClientRect();
		return handHandles.map((h) => {
			const v = h.mesh.position.clone().project(camera);
			return { name: h.bone.name, x: rect.left + (v.x + 1) * rect.width / 2,
				y: rect.top + (1 - v.y) * rect.height / 2 };
		});
	},
	getEdits() {
		return { format: "3d-pipeline-bone-edits-v1",
			asset: currentAsset ? currentAsset.name : null,
			bones: Object.fromEntries(handEdits) };
	},
	probeScreen(x, y) {
		const ray = new THREE.Raycaster();
		ray.setFromCamera(pointerNdc({ clientX: x, clientY: y }), camera);
		return ray.intersectObjects(handHandles.map((h) => h.mesh), false)
			.map((i) => i.object.userData.boneName || i.object.name);
	},
	debugHand(name) {
		const h = handHandles.find((x) => x.bone.name === name);
		if (!h) return null;
		return { local: [h.mesh.position.x, h.mesh.position.y, h.mesh.position.z],
			world: [h.mesh.matrixWorld.elements[12], h.mesh.matrixWorld.elements[13], h.mesh.matrixWorld.elements[14]],
			bone: [h.bone.matrixWorld.elements[12], h.bone.matrixWorld.elements[13], h.bone.matrixWorld.elements[14]],
			camera: [camera.position.x, camera.position.y, camera.position.z],
			rect: renderer.domElement.getBoundingClientRect().toJSON() };
	},
	bindCheck(name) {
		if (!activeSkeleton) return null;
		const i = activeSkeleton.bones.findIndex((b) => b.name === name);
		if (i < 0) return null;
		const m = new THREE.Matrix4().multiplyMatrices(
			activeSkeleton.bones[i].matrixWorld, activeSkeleton.boneInverses[i]);
		return Array.from(m.elements);
	},
	resetToRest() { resetToRest(); },
	syncBindMatrices() { syncBindMatrices(); },
	findSkinVertex(boneName) {
		let mesh = null;
		object.traverse((o) => { if (!mesh && o.isSkinnedMesh) mesh = o; });
		if (!mesh || !activeSkeleton) return -1;
		const idx = activeSkeleton.bones.findIndex((b) => b.name === boneName);
		if (idx < 0) return -1;
		const si = mesh.geometry.attributes.skinIndex, sw = mesh.geometry.attributes.skinWeight;
		for (let i = 0; i < sw.count; i++) {
			for (let j = 0; j < 4; j++) {
				if (si.getComponent(i, j) === idx && sw.getComponent(i, j) > 0.5) return i;
			}
		}
		return -1;
	},
	vertexWorld(idx) {
		let mesh = null;
		object.traverse((o) => { if (!mesh && o.isSkinnedMesh) mesh = o; });
		if (!mesh || !activeSkeleton) return null;
		const g = mesh.geometry;
		const p = g.attributes.position, si = g.attributes.skinIndex, sw = g.attributes.skinWeight;
		const base = new THREE.Vector3().fromBufferAttribute(p, idx);
		const out = new THREE.Vector3();
		for (let j = 0; j < 4; j++) {
			const bi = si ? si.getComponent(idx, j) : 0;
			const w = sw ? sw.getComponent(idx, j) : 0;
			if (w <= 0) continue;
			const b = activeSkeleton.bones[bi];
			if (!b) continue;
			const m = new THREE.Matrix4().multiplyMatrices(b.matrixWorld, activeSkeleton.boneInverses[bi]);
			out.add(base.clone().applyMatrix4(m).multiplyScalar(w));
		}
		return out.applyMatrix4(mesh.matrixWorld).toArray();
	},
};

// ── boot ──────────────────────────────────────────────────────────────────
window.addEventListener('error', (e) => {
	const m = document.getElementById('meta');
	if (m) m.innerHTML = `<div style="color:#f66"><strong>window error:</strong> ${escapeHtml(e.error && e.error.stack ? e.error.stack : e.message)}</div>`;
});
window.addEventListener('unhandledrejection', (e) => {
	const m = document.getElementById('meta');
	if (m) m.innerHTML = `<div style="color:#f66"><strong>unhandled rejection:</strong> ${escapeHtml(String(e.reason && e.reason.stack ? e.reason.stack : e.reason))}</div>`;
});
async function main() {
	setup();
	const manifest = await (await fetch("./manifest.json")).json();
	assetSelect.innerHTML = "";
	for (const a of manifest.assets) {
		const opt = document.createElement("option");
		opt.value = a.url;
		opt.textContent = a.name;
		assetSelect.appendChild(opt);
	}
	assetSelect.addEventListener("change", () => {
		const a = manifest.assets.find((x) => x.url === assetSelect.value);
		if (a) loadAsset(a).catch((e) => { statusEl.textContent = `error: ${e.message || e}`; });
	});
	btnPlay.addEventListener("click", playPause);
	btnReset.addEventListener("click", reset);
	if (btnPlane) btnPlane.addEventListener("click", togglePlane);
	if (btnBones) btnBones.addEventListener("click", toggleBones);
	if (btnHandL) btnHandL.addEventListener("click", () => focusHand("Left"));
	if (btnHandR) btnHandR.addEventListener("click", () => focusHand("Right"));
	if (btnHandMode) btnHandMode.addEventListener("click", toggleHandMode);
	if (btnSkinMode) btnSkinMode.addEventListener("click", toggleSkinMode);
	if (btnHandEdit) btnHandEdit.addEventListener("click", toggleHandEdit);
	if (btnHandReset) btnHandReset.addEventListener("click", restoreBoneRest);
	if (btnHandExport) btnHandExport.addEventListener("click", exportHandEdits);
	// keyboard: space toggles play, arrow tabs through clips
	window.addEventListener("keydown", (e) => {
		if (e.code === "Space") { e.preventDefault(); playPause(); }
		else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
			if (!clips.length) return;
			const i = clips.findIndex((c) => c.name === currentClip);
			const next = e.key === "ArrowRight" ? (i + 1) % clips.length : (i - 1 + clips.length) % clips.length;
			setClip(clips[next].name);
		}
	});
	syncPlaneButton();
	syncBonesButton();
	const first = manifest.assets[0];
	if (first) { assetSelect.value = first.url; await loadAsset(first); }
	else statusEl.textContent = "manifest empty — run scripts/build_viewer_manifest.py";
}
main().catch((e) => { statusEl.textContent = `error: ${e.message || e}`; const m = document.getElementById("meta"); if (m) m.innerHTML = `<div style="color:#f66"><strong>catch:</strong> ${escapeHtml(e.stack || e.message || String(e))}</div>`; });
