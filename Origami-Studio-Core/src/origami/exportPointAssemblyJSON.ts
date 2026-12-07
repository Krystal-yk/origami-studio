import type { ConnectionTable } from './connectionTable';
import type { OrigamiModel } from './OrigamiModel';
import { alphaC } from './alphaDrive';
import { detectInterUnitZeroThicknessCollisions } from './interference';
import { extractUnitRim } from './unitRim';
import { applyAlphaDrive, foldUnitKinematic } from './unitKinematics';
import type { RigidPose, Vec3 } from './se3';

export interface PointAssemblyExportInput {
  model: OrigamiModel;
  omegaT: number;
  table: ConnectionTable;
  poses: readonly RigidPose[];
  proof: string;
  motionPath?: {
    driveInterval: { lower: number; upper: number };
    proof: string;
  };
}

function requireFiniteVec3(value: Vec3 | undefined, label: string): Vec3 {
  if (!value || value.length !== 3 || value.some((coordinate) => !Number.isFinite(coordinate))) {
    throw new Error(`Cannot export point assembly: ${label} has no finite 3D position.`);
  }
  return [...value] as Vec3;
}

export function serializePointAssemblyJSON(input: PointAssemblyExportInput): string {
  const { model, omegaT, table, poses, proof, motionPath } = input;
  if (!Number.isFinite(omegaT) || !proof.trim()) {
    throw new Error('Cannot export point assembly without a finite drive angle and construction proof.');
  }
  if (
    motionPath
    && (
      !Number.isFinite(motionPath.driveInterval.lower)
      || !Number.isFinite(motionPath.driveInterval.upper)
      || motionPath.driveInterval.lower > omegaT
      || motionPath.driveInterval.upper < omegaT
      || motionPath.driveInterval.lower >= motionPath.driveInterval.upper
      || !motionPath.proof.trim()
    )
  ) {
    throw new Error('Cannot export point assembly with an invalid or non-covering certified motion path.');
  }
  if (!Number.isFinite(model.thickness) || model.thickness <= 0) {
    throw new Error('Cannot export point assembly with non-positive or non-finite material thickness.');
  }
  if (table.verification !== 'verified' || table.connections.length === 0) {
    throw new Error('Cannot export point assembly from an unverified or empty connection table.');
  }
  if (poses.length !== table.unitCount || poses.some((pose) =>
    pose.rotation.length !== 9
    || pose.rotation.some((value) => !Number.isFinite(value))
    || pose.translation.length !== 3
    || pose.translation.some((value) => !Number.isFinite(value))
    || pose.center.length !== 3
    || pose.center.some((value) => !Number.isFinite(value)))) {
    throw new Error('Cannot export point assembly with missing or invalid rigid poses.');
  }

  const drivenModel = model.clone();
  const rim = extractUnitRim(drivenModel);
  if (!rim) throw new Error('Cannot export point assembly without an identifiable unit rim.');
  applyAlphaDrive(drivenModel, omegaT, rim);
  const fold = foldUnitKinematic(model, omegaT);
  if (!fold.kinematicTree || fold.vertexPositions.size === 0) {
    throw new Error('Cannot export point assembly without a complete local rigid-fold realization.');
  }
  const collisionScreen = detectInterUnitZeroThicknessCollisions(
    model,
    fold,
    [...poses],
    rim.rays.map((ray) => ray.qId),
    table.connections,
    1e-8,
    table.templateVertexContacts,
  );
  const localVertices = [...model.vertices.values()].map((vertex) => ({
    id: vertex.id,
    net: [vertex.x, vertex.y] as [number, number],
    folded: requireFiniteVec3(fold.vertexPositions.get(vertex.id), `vertex "${vertex.id}"`),
    rimRole: vertex.rimRole ?? null,
  }));
  const vertexIds = new Set(localVertices.map((vertex) => vertex.id));
  const faces = [...model.faces.values()].map((face) => {
    if (face.vertexIds.length < 3 || face.vertexIds.some((id) => !vertexIds.has(id))) {
      throw new Error(`Cannot export point assembly: face "${face.id}" has invalid vertices.`);
    }
    return {
      id: face.id,
      vertexIds: [...face.vertexIds],
      kind: face.atomicKind ?? null,
    };
  });
  const qVertexId = (slot: string): string => {
    const match = /^q([1-3])$/.exec(slot);
    const ray = match ? rim.rays[Number(match[1]) - 1] : undefined;
    if (!ray) throw new Error(`Cannot export point assembly: unsupported point-contact slot "${slot}".`);
    return ray.qId;
  };
  const connections = [...table.connections, ...(table.templateVertexContacts ?? [])]
    .flatMap((connection) => {
    if (
      !Number.isInteger(connection.unitA)
      || connection.unitA < 0
      || connection.unitA >= table.unitCount
      || !Number.isInteger(connection.unitB)
      || connection.unitB < 0
      || connection.unitB >= table.unitCount
    ) {
      throw new Error(`Cannot export point assembly: contact "${connection.id}" references an invalid unit.`);
    }
    const contact = (
      id: string,
      slotA: string,
      slotB: string,
    ) => ({
      id,
      unitA: connection.unitA,
      slotA,
      vertexAId: qVertexId(slotA),
      unitB: connection.unitB,
      slotB,
      vertexBId: qVertexId(slotB),
      kind: connection.kind,
    });
    const contacts = [contact(connection.id, connection.slotA, connection.slotB)];
    if (connection.sharedQEdge) {
      contacts.push(contact(
        `${connection.id}:shared-edge-end`,
        connection.sharedQEdge.slotAEnd,
        connection.sharedQEdge.slotBEnd,
      ));
    }
    return contacts;
  });

  return `${JSON.stringify({
    schema: 'origami-point-assembly/v1',
    readiness: 'certified-point-contact-existence',
    coordinateUnits: 'same-as-source-pattern',
    drive: { omegaT, alphaCRad: alphaC(omegaT) },
    unitGeometry: {
      thickness: model.thickness,
      vertices: localVertices,
      creases: [...drivenModel.creases.values()].map((crease) => ({
        id: crease.id,
        v1: crease.v1,
        v2: crease.v2,
        type: crease.type,
        foldAngleRad: crease.foldAngle,
        rimRole: crease.rimRole ?? null,
      })),
      faces,
    },
    units: poses.map((pose, index) => ({
      index,
      pose: {
        rotationRowMajor: [...pose.rotation],
        translation: [...pose.translation],
        center: [...pose.center],
      },
    })),
    pointContacts: connections,
    certification: {
      status: 'certified-exists',
      proof,
      motionPath: motionPath
        ? {
            status: 'certified-point-contact-path',
            driveInterval: [motionPath.driveInterval.lower, motionPath.driveInterval.upper],
            proof: motionPath.proof,
          }
        : { status: 'not-certified' },
      uniqueness: 'not-certified',
      watertightness: 'not-certified',
      solidWorksRebuild: 'not-tested',
      staticInterUnitCollisionScreen: {
        status: collisionScreen.collidingUnitPairs.length > 0
          ? 'intersections-detected'
          : 'no-intersections-detected',
        method: 'zero-thickness-triangle-sat-at-exported-drive-angle',
        driveAngle: omegaT,
        checkedUnitPairCount: collisionScreen.checkedUnitPairCount,
        collidingUnitPairs: collisionScreen.collidingUnitPairs,
        collidingPanelPairs: collisionScreen.collidingPanelPairs,
        maxQContactGap: collisionScreen.maxQContactGap,
        certified: false,
      },
      limitations: [
        'Point-contact existence does not certify root uniqueness, collision freedom over the drive path, or a watertight shell.',
        'Coordinates and rigid poses are serialized as finite-precision numbers for CAD reconstruction.',
        'The static triangle-intersection screen is a diagnostic at the exported drive angle, not an interval collision proof.',
        'SolidWorks feature creation and rebuild have not been tested by this file.',
      ],
    },
  }, null, 2)}\n`;
}
