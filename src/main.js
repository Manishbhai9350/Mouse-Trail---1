import "./style.css";
import * as THREE from "three/webgpu";
import {
  Fn,
  uv,
  uniform,
  vec2,
  vec3,
  vec4,
  float,
  int,
  length,
  normalize,
  smoothstep,
  fract,
  abs,
  mix,
  max,
  clamp,
  select,
  If,
  instancedArray,
  instanceIndex,
} from "three/tsl";

const canvas = document.querySelector("canvas");

// 1. Scene, Camera & WebGPU Renderer
const scene = new THREE.Scene();

const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
camera.position.z = 1;

const renderer = new THREE.WebGPURenderer({ antialias: true, canvas });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
if (!canvas) {
  document.body.appendChild(renderer.domElement);
}

// 2. Uniforms (using clean u-prefix convention)
const uTime = uniform(0);
const uResolution = uniform(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
);
const uMouse = uniform(new THREE.Vector2(0.5, 0.5));
const uMousePrev = uniform(new THREE.Vector2(0.5, 0.5));
const uMouseDelta = uniform(new THREE.Vector2(0, 0));

// Thin nib capture + outward growth + backtrack/shrink uniforms
const uRadius = uniform(0.025);
const uSpread = uniform(0.24);
const uDecay = uniform(0.006);
const uBacktrackThreshold = uniform(0.22);
const uBacktrackRate = uniform(0.032);

const GRID_W = 128;
const GRID_H = 128;
const CELL_COUNT = GRID_W * GRID_H;

// 3. Ping-Pong GPU Storage Buffers
const dirA = instancedArray(CELL_COUNT, "vec2");
const dirB = instancedArray(CELL_COUNT, "vec2");

const intA = instancedArray(CELL_COUNT, "float");
const intB = instancedArray(CELL_COUNT, "float");

const phaseA = instancedArray(CELL_COUNT, "float");
const phaseB = instancedArray(CELL_COUNT, "float");

const computeInit = Fn(() => {
  const i = instanceIndex;

  dirA.element(i).assign(vec2(0.0, 0.0));
  dirB.element(i).assign(vec2(0.0, 0.0));

  intA.element(i).assign(0.0);
  intB.element(i).assign(0.0);

  phaseA.element(i).assign(1.0);
  phaseB.element(i).assign(1.0);
})().compute(CELL_COUNT);

const toIndex = (x, y) => {
  const cx = clamp(x, int(0), int(GRID_W - 1));
  const cy = clamp(y, int(0), int(GRID_H - 1));
  return cy.mul(int(GRID_W)).add(cx);
};

// Builds one ping-pong pass reading from (*In) and writing to (*Out)
const makeFieldKernel = (dIn, iIn, pIn, dOut, iOut, pOut) =>
  Fn(() => {
    const i = instanceIndex;

    const gx = i.mod(int(GRID_W));
    const gy = i.div(int(GRID_W));
    const cellUv = vec2(
      float(gx).add(0.5).div(float(GRID_W)),
      float(gy).add(0.5).div(float(GRID_H)),
    ).toVar("cellUv");

    const dir = dIn.element(i).toVar("dir");
    const intensity = iIn.element(i).toVar("intensity");
    const phase = pIn.element(i).toVar("phase");

    // 1. Outward emission / spread from 4-way neighbors
    const nLeft = iIn.element(toIndex(gx.sub(1), gy));
    const nRight = iIn.element(toIndex(gx.add(1), gy));
    const nDown = iIn.element(toIndex(gx, gy.sub(1)));
    const nUp = iIn.element(toIndex(gx, gy.add(1)));

    const dLeft = dIn.element(toIndex(gx.sub(1), gy));
    const dRight = dIn.element(toIndex(gx.add(1), gy));
    const dDown = dIn.element(toIndex(gx, gy.sub(1)));
    const dUp = dIn.element(toIndex(gx, gy.add(1)));

    const neighborAvg = nLeft
      .add(nRight)
      .add(nDown)
      .add(nUp)
      .mul(0.25)
      .toVar("neighborAvg");

    const spreadGain = max(float(0.0), neighborAvg.sub(intensity))
      .mul(uSpread)
      .toVar("spreadGain");

    const maxN1 = max(nLeft, nRight);
    const maxN2 = max(nDown, nUp);
    const bestDir = select(
      maxN1.greaterThan(maxN2),
      select(nLeft.greaterThan(nRight), dLeft, dRight),
      select(nDown.greaterThan(nUp), dDown, dUp),
    );

    If(spreadGain.greaterThan(0.0001), () => {
      intensity.addAssign(spreadGain);
      dir.assign(mix(dir, bestDir, 0.55));
      phase.assign(1.0);
    });

    // 2. Thin lighter-nib capture within uRadius (overwrites active state on movement)
    const aspect = uResolution.x.div(uResolution.y);
    const toCell = cellUv.sub(uMouse).toVar("toCell");
    const distVec = vec2(toCell.x.mul(aspect), toCell.y);
    const dist = length(distVec).toVar("dist");

    const falloff = float(1.0)
      .sub(smoothstep(0.0, uRadius, dist))
      .toVar("falloff");
    const speed = length(uMouseDelta).toVar("speed");

    If(falloff.greaterThan(0.001).and(speed.greaterThan(0.0001)), () => {
      const moveDir = normalize(uMouseDelta);
      dir.assign(moveDir);
      intensity.assign(
        max(intensity, clamp(falloff.mul(speed.mul(22.0)), 0.0, 1.0)),
      );
      phase.assign(1.0);
    });

    // 3. Decay intensity over time
    intensity.subAssign(uDecay);

    // 4. Below uBacktrackThreshold: flip to backtrack/undo (-1.0) and shrink
    If(
      intensity.lessThan(uBacktrackThreshold).and(intensity.greaterThan(0.0)),
      () => {
        phase.assign(-1.0);
        dir.assign(dir.negate());
        intensity.subAssign(uBacktrackRate);
      },
    );

    // 5. Reset once shrunk all the way back to 0
    If(intensity.lessThanEqual(0.0), () => {
      intensity.assign(0.0);
      phase.assign(1.0);
      dir.assign(vec2(0.0, 0.0));
    });

    dOut.element(i).assign(dir);
    iOut.element(i).assign(intensity);
    pOut.element(i).assign(phase);
  })().compute(CELL_COUNT);

const computeStepA = makeFieldKernel(dirA, intA, phaseA, dirB, intB, phaseB);
const computeStepB = makeFieldKernel(dirB, intB, phaseB, dirA, intA, phaseA);

// 4. TSL Material Pattern reading from the latest ping-pong buffer (B)
const material = new THREE.MeshBasicNodeMaterial();

const renderPattern = Fn(() => {
  const st = uv().toVar("st");

  const gx = clamp(int(st.x.mul(float(GRID_W))), int(0), int(GRID_W - 1));
  const gy = clamp(int(st.y.mul(float(GRID_H))), int(0), int(GRID_H - 1));
  const cellIndex = gy.mul(int(GRID_W)).add(gx);

  const cellDir = dirB.element(cellIndex).toVar("cellDir");
  const cellIntensity = intB.element(cellIndex).toVar("cellIntensity");
  const cellPhase = phaseB.element(cellIndex).toVar("cellPhase");

  const signedEffect = cellIntensity.mul(cellPhase).toVar("signedEffect");
  const warpedUv = st
    .sub(cellDir.mul(signedEffect).mul(0.08))
    .toVar("warpedUv");

  const gridScale = float(18.0);
  const gridUv = fract(warpedUv.mul(gridScale)).sub(0.5);
  const line = max(abs(gridUv.x), abs(gridUv.y));
  const gridMask = smoothstep(0.46, 0.49, line);

  const baseColor = vec3(0.05, 0.06, 0.09);
  const lineColor = vec3(0.2, 0.35, 0.55);
  const forwardColor = vec3(0.25, 0.9, 0.85);
  const backtrackColor = vec3(0.95, 0.45, 0.25);

  const activeTint = select(
    cellPhase.greaterThan(0.0),
    forwardColor,
    backtrackColor,
  );
  const color = mix(baseColor, lineColor, gridMask).toVar("color");
  color.assign(
    mix(color, activeTint, clamp(cellIntensity, 0.0, 1.0).mul(0.75)),
  );

  return vec4(color, 1.0);
});

material.colorNode = renderPattern();

// 5. Full-screen Plane
const geometry = new THREE.PlaneGeometry(2, 2);
const plane = new THREE.Mesh(geometry, material);
scene.add(plane);

// 6. Pointer Tracking (normalized 0..1 matching UV space)
const mouseTarget = new THREE.Vector2(0.5, 0.5);

const updatePointer = (event) => {
  mouseTarget.x = event.clientX / window.innerWidth;
  mouseTarget.y = 1.0 - event.clientY / window.innerHeight;
};

window.addEventListener("pointermove", updatePointer);

// 7. Resize Handling
window.addEventListener("resize", () => {
  const width = window.innerWidth;
  const height = window.innerHeight;
  renderer.setSize(width, height);
  uResolution.value.set(width, height);
});

// 8. Animation Loop
const clock = new THREE.Clock();
let frameCount = 0;

renderer.init().then(async () => {
  await renderer.computeAsync(computeInit);

  const animate = () => {
    uTime.value = clock.getElapsedTime();

    uMousePrev.value.copy(uMouse.value);
    uMouse.value.copy(mouseTarget);
    uMouseDelta.value.subVectors(uMouse.value, uMousePrev.value);

    // Alternate A -> B and B -> A each frame
    if (frameCount % 2 === 0) {
      renderer.compute(computeStepA);
    } else {
      renderer.compute(computeStepB);
    }
    frameCount++;

    renderer.render(scene, camera);
  };

  renderer.setAnimationLoop(animate);
});
