import { NeuralNetwork } from '../../../src';

export interface Genome {
  weights: Float32Array[];
  biases: Float32Array[];
  id: number; // Matches ant.id
  fitness?: number;
}

export const INPUT_H = 7;
export const INPUT_W = 7;
export const INPUT_C = 23;
/** Move head only: Stay, Up, Down, Left, Right (softmax + CE). */
export const OUTPUT_SIZE = 5;

/** Matches game.ts: foodCarried / 5 */
const FOOD_CARRIED_LEVELS = [0.2, 0.6, 1.0];

export interface PretrainingScenario {
  inputActivations: Float32Array[];
  targetActivations: Float32Array[];
}

function axisMoveToward(dx: number, dy: number): number {
  // 1=Up, 2=Down, 3=Left, 4=Right (Stay=0 unused here)
  if (Math.abs(dx) > Math.abs(dy)) {
    return dx > 0 ? 4 : 3;
  }
  if (Math.abs(dy) > Math.abs(dx)) {
    return dy > 0 ? 2 : 1;
  }
  if (dx !== 0) return dx > 0 ? 4 : 3;
  if (dy !== 0) return dy > 0 ? 2 : 1;
  return 0;
}

function moveAwayFrom(dx: number, dy: number): number {
  return axisMoveToward(-dx, -dy);
}

function normalizeDir(dx: number, dy: number): { dx: number; dy: number } {
  const dist = Math.sqrt(dx * dx + dy * dy);
  if (dist <= 0) return { dx: 0, dy: 0 };
  return { dx: dx / dist, dy: dy / dist };
}

export function generatePretrainingScenarios(): PretrainingScenario {
  const inputActivations: Float32Array[] = [];
  const targetActivations: Float32Array[] = [];

  const addScenario = (params: {
    foodPos?: { dx: number; dy: number };
    foodPatchPos?: { dx: number; dy: number };
    rockPositions?: { dx: number; dy: number }[];
    enemyQueenPos?: { dx: number; dy: number };
    friendlyQueenPos?: { dx: number; dy: number };
    enemyAntPos?: { dx: number; dy: number };
    /** Single move for softmax one-hot target. */
    forcedMove: number;
    foodCarried?: number;
    health?: number;
    hunger?: number;
    queenDir?: { dx: number; dy: number };
    colonySize?: number;
  }) => {
    const {
      foodPos,
      foodPatchPos,
      rockPositions = [],
      enemyQueenPos,
      friendlyQueenPos,
      enemyAntPos,
      forcedMove,
      foodCarried = 0,
      health = 1.0,
      hunger = 0.75,
      queenDir = { dx: 0, dy: 0 },
      colonySize = 0.2,
    } = params;

    const inputs = new Float32Array(INPUT_H * INPUT_W * INPUT_C);
    const targets = new Float32Array(OUTPUT_SIZE);
    const qDir = normalizeDir(queenDir.dx, queenDir.dy);

    for (let gy = 0; gy < INPUT_H; gy++) {
      for (let gx = 0; gx < INPUT_W; gx++) {
        const baseIdx = (gy * INPUT_W + gx) * INPUT_C;
        inputs[baseIdx + 8] = 1.0; // Dirt
        inputs[baseIdx + 11] = health;
        inputs[baseIdx + 12] = hunger;
        inputs[baseIdx + 13] = foodCarried;
        inputs[baseIdx + 14] = qDir.dx;
        inputs[baseIdx + 15] = qDir.dy;
        inputs[baseIdx + 22] = colonySize;
      }
    }

    const centerIdx = (3 * INPUT_W + 3) * INPUT_C;
    inputs[centerIdx + 2] = 1.0; // Friendly Ant
    inputs[centerIdx + 8] = 0.0;

    const place = (dx: number, dy: number, channel: number) => {
      const gx = dx + 3;
      const gy = dy + 3;
      if (gx >= 0 && gx < 7 && gy >= 0 && gy < 7) {
        const idx = (gy * INPUT_W + gx) * INPUT_C;
        inputs[idx + channel] = 1.0;
        inputs[idx + 8] = 0.0;
      }
    };

    if (foodPos) place(foodPos.dx, foodPos.dy, 0);
    if (foodPatchPos) {
      place(foodPatchPos.dx, foodPatchPos.dy, 0);
      place(foodPatchPos.dx + 1, foodPatchPos.dy, 0);
      place(foodPatchPos.dx, foodPatchPos.dy + 1, 0);
      place(foodPatchPos.dx + 1, foodPatchPos.dy + 1, 0);
    }
    for (const rock of rockPositions) {
      place(rock.dx, rock.dy, 1);
    }
    if (friendlyQueenPos) {
      // Queens are 2×2 in-game; place a 2×2 friendly queen patch when it fits.
      place(friendlyQueenPos.dx, friendlyQueenPos.dy, 4);
      place(friendlyQueenPos.dx + 1, friendlyQueenPos.dy, 4);
      place(friendlyQueenPos.dx, friendlyQueenPos.dy + 1, 4);
      place(friendlyQueenPos.dx + 1, friendlyQueenPos.dy + 1, 4);
    }
    if (enemyQueenPos) place(enemyQueenPos.dx, enemyQueenPos.dy, 5);
    if (enemyAntPos) place(enemyAntPos.dx, enemyAntPos.dy, 3);

    const move = Math.max(0, Math.min(4, forcedMove));
    targets[move] = 1.0;

    inputActivations.push(inputs);
    targetActivations.push(targets);
  };

  const cardinalQueenDirs = [
    { dx: 1, dy: 0 },
    { dx: -1, dy: 0 },
    { dx: 0, dy: 1 },
    { dx: 0, dy: -1 },
    { dx: 0.7, dy: 0.7 },
    { dx: -0.7, dy: 0.7 },
    { dx: 0.7, dy: -0.7 },
    { dx: -0.7, dy: -0.7 },
  ];

  const adjacentDirs = [
    { dx: 0, dy: -1, sideA: 3, sideB: 4 },
    { dx: 0, dy: 1, sideA: 3, sideB: 4 },
    { dx: -1, dy: 0, sideA: 1, sideB: 2 },
    { dx: 1, dy: 0, sideA: 1, sideB: 2 },
  ];

  // -------------------------------------------------------------------------
  // 1. Food seeking (empty)
  // -------------------------------------------------------------------------
  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      if (dx === 0 && dy === 0) continue;

      const distractorQueen = cardinalQueenDirs[(Math.abs(dx) * 3 + Math.abs(dy)) % cardinalQueenDirs.length];

      if (Math.abs(dx) === Math.abs(dy)) {
        addScenario({
          foodPos: { dx, dy },
          rockPositions: [{ dx: 0, dy: Math.sign(dy) }],
          forcedMove: dx > 0 ? 4 : 3,
          queenDir: distractorQueen,
          foodCarried: 0,
        });
        addScenario({
          foodPos: { dx, dy },
          rockPositions: [{ dx: Math.sign(dx), dy: 0 }],
          forcedMove: dy > 0 ? 2 : 1,
          queenDir: distractorQueen,
          foodCarried: 0,
        });
      } else {
        addScenario({
          foodPos: { dx, dy },
          forcedMove: axisMoveToward(dx, dy),
          queenDir: distractorQueen,
          foodCarried: 0,
        });
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. 2×2 food patches
  // -------------------------------------------------------------------------
  const patchConfigs = [
    { dx: 1, dy: 1 },
    { dx: -2, dy: 1 },
    { dx: 1, dy: -2 },
    { dx: -2, dy: -2 },
  ];
  for (const patch of patchConfigs) {
    addScenario({
      foodPatchPos: patch,
      forcedMove: axisMoveToward(patch.dx + 0.5, patch.dy + 0.5),
      foodCarried: 0,
      queenDir: { dx: 0, dy: 0 },
    });
  }

  // -------------------------------------------------------------------------
  // 3. Return home when carrying food
  // -------------------------------------------------------------------------
  for (const qDir of cardinalQueenDirs) {
    for (const carried of FOOD_CARRIED_LEVELS) {
      addScenario({
        foodCarried: carried,
        queenDir: qDir,
        forcedMove: axisMoveToward(qDir.dx, qDir.dy),
      });

      addScenario({
        foodPos: {
          dx: qDir.dx !== 0 ? -Math.sign(qDir.dx) * 2 : 0,
          dy: qDir.dy !== 0 ? -Math.sign(qDir.dy) * 2 : 0,
        },
        foodCarried: carried,
        queenDir: qDir,
        forcedMove: axisMoveToward(qDir.dx, qDir.dy),
      });
    }

    if (qDir.dx !== 0 && qDir.dy !== 0) {
      addScenario({
        foodCarried: 1.0,
        queenDir: qDir,
        rockPositions: [{ dx: 0, dy: Math.sign(qDir.dy) }],
        forcedMove: qDir.dx > 0 ? 4 : 3,
      });
      addScenario({
        foodCarried: 1.0,
        queenDir: qDir,
        rockPositions: [{ dx: Math.sign(qDir.dx), dy: 0 }],
        forcedMove: qDir.dy > 0 ? 2 : 1,
      });
    }
  }

  // -------------------------------------------------------------------------
  // 4. Leave nest when empty — compass only + friendly queen in view
  // -------------------------------------------------------------------------
  for (const qDir of cardinalQueenDirs) {
    addScenario({
      foodCarried: 0,
      queenDir: qDir,
      forcedMove: moveAwayFrom(qDir.dx, qDir.dy),
    });
  }

  // Friendly 2×2 queen nearby (matches live nest FOV) — leave immediately.
  // Top-left offsets chosen so the 2×2 patch never covers the ant at (0,0).
  const nestOffsets = [
    { dx: -2, dy: -2 },
    { dx: -1, dy: -2 },
    { dx: 0, dy: -2 },
    { dx: -2, dy: -1 },
    { dx: -2, dy: 0 },
    { dx: 1, dy: -2 },
    { dx: -2, dy: 1 },
    { dx: 1, dy: 0 },
    { dx: 0, dy: 1 },
  ];
  for (const nest of nestOffsets) {
    const centerDx = nest.dx + 0.5;
    const centerDy = nest.dy + 0.5;
    addScenario({
      friendlyQueenPos: nest,
      foodCarried: 0,
      queenDir: { dx: centerDx, dy: centerDy },
      forcedMove: moveAwayFrom(centerDx, centerDy),
    });
    addScenario({
      friendlyQueenPos: nest,
      foodCarried: 0,
      hunger: 0.4,
      health: 0.6,
      queenDir: { dx: centerDx, dy: centerDy },
      forcedMove: moveAwayFrom(centerDx, centerDy),
    });
  }

  // -------------------------------------------------------------------------
  // 5. Rock / OOB avoidance
  // -------------------------------------------------------------------------
  for (const dir of adjacentDirs) {
    addScenario({
      foodCarried: 0,
      queenDir: { dx: -dir.dx, dy: -dir.dy },
      rockPositions: [{ dx: dir.dx, dy: dir.dy }],
      forcedMove: dir.sideA,
    });
    addScenario({
      foodCarried: 1.0,
      queenDir: { dx: dir.dx, dy: dir.dy },
      rockPositions: [{ dx: dir.dx, dy: dir.dy }],
      forcedMove: dir.sideB,
    });

    if (dir.dx !== 0) {
      addScenario({
        foodPos: { dx: dir.dx * 2, dy: 0 },
        rockPositions: [{ dx: dir.dx, dy: 0 }],
        foodCarried: 0,
        forcedMove: 1,
        queenDir: { dx: 0, dy: 0 },
      });
    } else {
      addScenario({
        foodPos: { dx: 0, dy: dir.dy * 2 },
        rockPositions: [{ dx: 0, dy: dir.dy }],
        foodCarried: 0,
        forcedMove: 4,
        queenDir: { dx: 0, dy: 0 },
      });
    }
  }

  for (const edge of [
    { rocks: [-3, -2, -1, 0, 1, 2, 3].map((x) => ({ dx: x, dy: -3 })), avoid: 1, go: 2 },
    { rocks: [-3, -2, -1, 0, 1, 2, 3].map((x) => ({ dx: x, dy: 3 })), avoid: 2, go: 1 },
    { rocks: [-3, -2, -1, 0, 1, 2, 3].map((y) => ({ dx: -3, dy: y })), avoid: 3, go: 4 },
    { rocks: [-3, -2, -1, 0, 1, 2, 3].map((y) => ({ dx: 3, dy: y })), avoid: 4, go: 3 },
  ]) {
    addScenario({
      rockPositions: edge.rocks,
      foodCarried: 0,
      queenDir: { dx: 0, dy: 0 },
      forcedMove: edge.go,
    });
    addScenario({
      rockPositions: edge.rocks,
      foodCarried: 1.0,
      queenDir:
        edge.avoid === 1 ? { dx: 0, dy: -1 }
        : edge.avoid === 2 ? { dx: 0, dy: 1 }
        : edge.avoid === 3 ? { dx: -1, dy: 0 }
        : { dx: 1, dy: 0 },
      forcedMove: edge.go,
    });
  }

  // -------------------------------------------------------------------------
  // 6. Flee enemies when weak; flee enemy queen when carrying food
  // -------------------------------------------------------------------------
  for (const dir of adjacentDirs) {
    addScenario({
      enemyAntPos: { dx: dir.dx, dy: dir.dy },
      health: 0.2,
      hunger: 0.2,
      foodCarried: 0,
      forcedMove: moveAwayFrom(dir.dx, dir.dy),
      queenDir: { dx: 0, dy: 0 },
    });
    addScenario({
      enemyQueenPos: { dx: dir.dx, dy: dir.dy },
      foodCarried: 1.0,
      forcedMove: moveAwayFrom(dir.dx, dir.dy),
      queenDir: { dx: 0, dy: 0 },
    });
  }

  return { inputActivations, targetActivations };
}

export async function runPretraining(
  nn: NeuralNetwork,
  progressCallback?: (epoch: number, loss: number) => void
): Promise<Genome> {
  const { inputActivations, targetActivations } = generatePretrainingScenarios();

  await nn.resetParameters("xavier");

  await nn.train({
    inputActivations,
    targetActivations,
    // Soft ceiling — usually stops earlier via patience.
    epochs: 2000,
    learningRate: 0.05,
    earlyStoppingPatience: 100,
    earlyStoppingMinDelta: 1e-4,
    progressCallback,
  });

  const weights: Float32Array[] = [null as any];
  const biases: Float32Array[] = [null as any];

  for (let i = 1; i < nn.layers.length; i++) {
    const buffer = nn.layerBuffers[i];
    if (buffer.weights) {
      weights.push(new Float32Array(await buffer.weights.read()));
    } else {
      weights.push(null as any);
    }
    if (buffer.biases) {
      biases.push(new Float32Array(await buffer.biases.read()));
    } else {
      biases.push(null as any);
    }
  }

  return { weights, biases, id: -1, fitness: 1000 };
}
