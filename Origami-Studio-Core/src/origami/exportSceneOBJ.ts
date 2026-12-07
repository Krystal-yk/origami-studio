import * as THREE from 'three';
import { OrigamiModel } from './OrigamiModel';
import { foldTo3D } from './foldTo3D';
import { closureAuditFailureMessage } from './kinematicClosure';

function downloadBlob(filename: string, text: string, mime: string) {
  const blob = new Blob([text], { type: mime });
  const objectUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = objectUrl;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

function meshToOBJ(
  positions: Float32Array,
  indices: Uint32Array,
  name: string,
  vOffset: { n: number },
  flip: boolean,
): string {
  const lines: string[] = [`g ${name}`];
  const base = vOffset.n;
  for (let i = 0; i < positions.length; i += 3) {
    lines.push(
      `v ${positions[i].toFixed(6)} ${positions[i + 1].toFixed(6)} ${positions[i + 2].toFixed(6)}`,
    );
  }
  for (let i = 0; i < indices.length; i += 3) {
    const a = base + indices[i] + 1;
    const b = base + indices[i + 1] + 1;
    const c = base + indices[i + 2] + 1;
    lines.push(flip ? `f ${a} ${c} ${b}` : `f ${a} ${b} ${c}`);
  }
  vOffset.n += positions.length / 3;
  return lines.join('\n');
}

function appendPrimitiveOBJ(
  geom: THREE.BufferGeometry,
  name: string,
  world: THREE.Matrix4,
  vOffset: { n: number },
  out: string[],
) {
  const g = geom.clone();
  g.applyMatrix4(world);
  const pos = g.getAttribute('position') as THREE.BufferAttribute;
  const idx = g.getIndex();
  const positions = new Float32Array(pos.array);
  if (!idx) {
    g.dispose();
    return;
  }
  const indices = new Uint32Array(idx.array);
  out.push(meshToOBJ(positions, indices, name, vOffset, false));
  g.dispose();
}

/**
 * Wavefront OBJ: origami panels + motor boxes + linear cylinders (triangle soup).
 * Groups (`g`) are named for SolidWorks / CAD import as separate bodies.
 */
export function buildOrigamiSceneOBJ(model: OrigamiModel, foldFraction: number): string {
  const r = foldTo3D(model, foldFraction);
  const weldFailure = closureAuditFailureMessage(r.closureAudit);
  if (weldFailure) throw new Error(weldFailure);
  const parts: string[] = [
    '# Origami Studio — panels + actuator placeholders',
    '# Units: model space (matches 3D preview centroid at origin)',
    '',
  ];
  const vOff = { n: 0 };

  const center = new THREE.Vector3();
  if (r.positions.length > 0) {
    const bb = new THREE.Box3().setFromArray(r.positions);
    bb.getCenter(center);
  }

  const pos = new Float32Array(r.positions);
  for (let i = 0; i < pos.length; i += 3) {
    pos[i] -= center.x;
    pos[i + 1] -= center.y;
    pos[i + 2] -= center.z;
  }
  parts.push(meshToOBJ(pos, new Uint32Array(r.indices), 'origami_panels', vOff, false));

  const cubeG = new THREE.BoxGeometry(0.05, 0.05, 0.08);
  const cylG = new THREE.CylinderGeometry(0.022, 0.022, 1, 10, 1);

  for (const a of model.actuators.values()) {
    if (a.kind === 'motor') {
      const eps = r.creaseEndpoints.get(a.creaseId);
      if (!eps) continue;
      const p1 = new THREE.Vector3(...eps.p1).sub(center);
      const p2 = new THREE.Vector3(...eps.p2).sub(center);
      const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
      const axis = new THREE.Vector3().subVectors(p2, p1);
      if (axis.lengthSq() < 1e-12) continue;
      axis.normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), axis);
      const m = new THREE.Matrix4().compose(mid, q, new THREE.Vector3(1, 1, 1));
      appendPrimitiveOBJ(cubeG, `motor_${a.creaseId}`, m, vOff, parts);
    } else if (a.kind === 'linear') {
      const ra = r.vertexPositions.get(a.v1);
      const rb = r.vertexPositions.get(a.v2);
      if (!ra || !rb) continue;
      const p1 = new THREE.Vector3(...ra).sub(center);
      const p2 = new THREE.Vector3(...rb).sub(center);
      const dir = new THREE.Vector3().subVectors(p2, p1);
      const len = dir.length();
      if (len < 1e-6) continue;
      dir.normalize();
      const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      const m = new THREE.Matrix4().compose(mid, q, new THREE.Vector3(1, 1, 1));
      const cyl = cylG.clone();
      cyl.scale(1, len, 1);
      appendPrimitiveOBJ(cyl, `linear_${a.id}`, m, vOff, parts);
      cyl.dispose();
    }
  }

  cubeG.dispose();
  cylG.dispose();

  return parts.join('\n');
}

export function downloadOrigamiOBJ(model: OrigamiModel, foldFraction: number) {
  downloadBlob('origami_studio_scene.obj', buildOrigamiSceneOBJ(model, foldFraction), 'model/obj');
}

export function buildAssemblyPreviewOBJ(
  mesh: { positions: Float32Array; indices: Uint32Array },
  previewStatus: string,
): string {
  const vertexCount = mesh.positions.length / 3;
  if (
    !Number.isInteger(vertexCount)
    || vertexCount < 3
    || mesh.indices.length < 3
    || mesh.indices.length % 3 !== 0
    || !mesh.positions.every(Number.isFinite)
    || !mesh.indices.every((index) => index < vertexCount)
  ) {
    throw new Error('The current 3D preview does not contain a valid triangle mesh to export.');
  }
  const status = previewStatus.replace(/[\r\n]+/g, ' ').trim();
  return [
    '# Origami Studio — exported current 3D assembly preview',
    `# Preview status: ${status || 'unverified'}`,
    '# Mesh export only; this file does not certify rigid kinematics or closed-shell status.',
    meshToOBJ(mesh.positions, mesh.indices, 'assembly_preview', { n: 0 }, false),
  ].join('\n');
}

export function downloadAssemblyPreviewOBJ(
  mesh: { positions: Float32Array; indices: Uint32Array },
  previewStatus: string,
) {
  downloadBlob(
    'origami_studio_assembly_preview.obj',
    buildAssemblyPreviewOBJ(mesh, previewStatus),
    'model/obj',
  );
}

export function downloadTextFile(filename: string, text: string, mime: string) {
  downloadBlob(filename, text, mime);
}
