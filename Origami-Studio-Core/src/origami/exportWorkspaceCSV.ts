import { OrigamiModel } from './OrigamiModel';
import {
  resolveWorkspaceVertexId,
  sampleWorkspaceTrajectory,
  WorkspaceTrajectory,
} from './foldTo3D';
import { downloadTextFile } from './exportSceneOBJ';

/** MATLAB-friendly header (readtable / plot3). */
export const WORKSPACE_CSV_HEADER = 'fold_fraction,vertex_x,vertex_y,vertex_z';

export function buildWorkspaceTrajectoryCSV(traj: WorkspaceTrajectory): string {
  const lines = [WORKSPACE_CSV_HEADER];
  for (const s of traj.samples) {
    lines.push(
      `${s.fraction.toFixed(6)},${s.position[0].toFixed(6)},${s.position[1].toFixed(6)},${s.position[2].toFixed(6)}`,
    );
  }
  return lines.join('\n');
}

export function workspaceTrajectoryCsvFilename(vertexId: string): string {
  return `workspace_trajectory_${vertexId}.csv`;
}

/** Copy-paste MATLAB script for 3D trajectory plot. */
export function buildMatlabWorkspacePlotScript(csvFilename: string): string {
  return `% Origami Studio — Resch / workspace vertex trajectory (import CSV below)
% File: ${csvFilename}
T = readtable('${csvFilename}');
plot3(T.vertex_x, T.vertex_y, T.vertex_z, 'o-', 'LineWidth', 1.2, 'MarkerSize', 4);
grid on; axis equal;
xlabel('X (mm)'); ylabel('Y (mm)'); zlabel('Z (mm)');
title('Resch unit vertex trajectory');
`;
}

export function downloadWorkspaceTrajectoryCSV(
  model: OrigamiModel,
  selectedVertexIds: string[],
  stepPercent = 1,
): { csv: string; vertexId: string; filename: string } | null {
  const vertexId = resolveWorkspaceVertexId(model, selectedVertexIds);
  if (!vertexId) return null;
  const traj = sampleWorkspaceTrajectory(model, vertexId, stepPercent);
  const csv = buildWorkspaceTrajectoryCSV(traj);
  const filename = workspaceTrajectoryCsvFilename(vertexId);
  downloadTextFile(filename, csv, 'text/csv');
  return { csv, vertexId, filename };
}
