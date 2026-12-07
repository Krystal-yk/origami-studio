import * as THREE from 'three';
import { OrigamiModel } from './OrigamiModel';
import { foldTo3D } from './foldTo3D';
import { vertexDistance3D } from './linearFoldSolve';
import { closureAuditFailureMessage } from './kinematicClosure';

function csvEscape(cell: string): string {
  if (/[",\n\r]/.test(cell)) return `"${cell.replace(/"/g, '""')}"`;
  return cell;
}

/**
 * robot_specs.csv — actuator origins (centroid-centered frame, same as OBJ export),
 * hinge/rod axis as unit vector, drive and measured quantities for SolidWorks mating.
 */
export function buildRobotSpecsCSV(model: OrigamiModel, foldFraction: number): string {
  const r = foldTo3D(model, foldFraction);
  const weldFailure = closureAuditFailureMessage(r.closureAudit);
  if (weldFailure) throw new Error(weldFailure);
  const center = new THREE.Vector3();
  if (r.positions.length > 0) {
    new THREE.Box3().setFromArray(r.positions).getCenter(center);
  }

  const header = [
    'actuator_id',
    'kind',
    'ref_crease_or_vertices',
    'origin_x',
    'origin_y',
    'origin_z',
    'axis_nx',
    'axis_ny',
    'axis_nz',
    'drive_command_rad',
    'hinge_effective_rad',
    'target_length_model',
    'actual_length_3d_model',
  ];

  const lines: string[][] = [header];

  for (const a of model.actuators.values()) {
    if (a.kind === 'motor') {
      const eps = r.creaseEndpoints.get(a.creaseId);
      if (!eps) continue;
      const p1 = new THREE.Vector3(...eps.p1).sub(center);
      const p2 = new THREE.Vector3(...eps.p2).sub(center);
      const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
      const axis = new THREE.Vector3().subVectors(p2, p1);
      const alen = axis.length();
      if (alen < 1e-9) continue;
      axis.multiplyScalar(1 / alen);
      const eff = model.effectiveFold(a.creaseId, foldFraction);
      lines.push([
        a.id,
        'motor',
        a.creaseId,
        mid.x.toFixed(6),
        mid.y.toFixed(6),
        mid.z.toFixed(6),
        axis.x.toFixed(6),
        axis.y.toFixed(6),
        axis.z.toFixed(6),
        a.angle.toFixed(6),
        eff.toFixed(6),
        '',
        alen.toFixed(6),
      ]);
    } else {
      const ra = r.vertexPositions.get(a.v1);
      const rb = r.vertexPositions.get(a.v2);
      if (!ra || !rb) continue;
      const va = new THREE.Vector3(...ra).sub(center);
      const vb = new THREE.Vector3(...rb).sub(center);
      const mid = new THREE.Vector3().addVectors(va, vb).multiplyScalar(0.5);
      const axis = new THREE.Vector3().subVectors(vb, va);
      const L = axis.length();
      if (L < 1e-9) continue;
      axis.multiplyScalar(1 / L);
      const actual = vertexDistance3D(model, foldFraction, a.v1, a.v2);
      lines.push([
        a.id,
        'linear',
        `${a.v1}|${a.v2}`,
        mid.x.toFixed(6),
        mid.y.toFixed(6),
        mid.z.toFixed(6),
        axis.x.toFixed(6),
        axis.y.toFixed(6),
        axis.z.toFixed(6),
        '',
        '',
        a.targetLength.toFixed(6),
        (actual ?? 0).toFixed(6),
      ]);
    }
  }

  return lines.map((row) => row.map(csvEscape).join(',')).join('\n');
}

export function downloadRobotSpecsCSV(model: OrigamiModel, foldFraction: number) {
  const body = buildRobotSpecsCSV(model, foldFraction);
  const blob = new Blob([body], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'robot_specs.csv';
  a.click();
  URL.revokeObjectURL(a.href);
}
