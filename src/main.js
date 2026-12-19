import "./style.css";
import * as THREE from "three/webgpu";
import {
  Fn,
  uv,
  uniform,
  vec2,
  vec4,
  float,
  int,
  length,
  normalize,
  max,
  clamp,
  select,
  fract,
  sin,
  cos,
  If,
  instancedArray,
  instanceIndex,
  texture,
  dot,
  mx_noise_float,
  mx_cell_noise_float,
  mx_fractal_noise_float,
} from "three/tsl";
import { SetupMouseCanvas } from "./mouse";
import { mx_perlin_noise_float } from "three/src/nodes/materialx/MaterialXNoise.js";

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

// 2. Uniforms synced by SetupMouseCanvas
const mouseUniform = uniform(new THREE.Vector2(0.5, 0.5));
const tangentUniform = uniform(new THREE.Vector2(0, 0));
const speedUniform = uniform(0);
const activityUniform = uniform(0);

const MouseSystem = SetupMouseCanvas({
  mouseUniform,
  tangentUniform,
  speedUniform,
  activityUniform,
});

// document.body.appendChild(MouseSystem.canvas);
// MouseSystem.canvas.classList.add("mouse-canvas");

const uTime = uniform(0);
const uResolution = uniform(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
);
const uMouseTex = texture(MouseSystem.texture);

const uBufferFlip = uniform(0);

const GRID_W = 512;
const GRID_H = 512;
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

const uDecay = uniform(0.967);
const uStepLoss = uniform(0.1);
const uAlignThresh = uniform(0.15);
const uBacktrackThreshold = uniform(0.03);
const uBacktrackRate = uniform(0.01);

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

    const curDir = dIn.element(i).toVar("curDir");
    const intensity = clamp(iIn.element(i), 0.0, 1.0).toVar("intensity");
    const phase = pIn.element(i).toVar("phase");

    // 1. Pull from 8 neighbors (vector points FROM neighbor TO current cell)
    const offsets = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
      [-1, -1],
      [-1, 1],
      [1, 1],
      [1, -1],
    ];

    for (const [ox, oy] of offsets) {
      const nx = clamp(gx.add(int(ox)), int(0), int(GRID_W - 1));
      const ny = clamp(gy.add(int(oy)), int(0), int(GRID_H - 1));
      const nIdx = ny.mul(int(GRID_W)).add(nx);

      const nPhase = pIn.element(nIdx);
      const nInt = iIn.element(nIdx);
      const nDir = dIn.element(nIdx);

      const toMe = normalize(
        vec2(float(-ox), float(-oy)).add(vec2(1e-5, 1e-5)),
      );
      const pulling = nPhase
        .greaterThan(0.0)
        .and(nInt.greaterThan(0.05))
        .and(dot(nDir, toMe).greaterThan(uAlignThresh));
      const cand = nInt.mul(float(1.0).sub(uStepLoss));

      If(pulling.and(cand.greaterThan(intensity)), () => {
        intensity.assign(cand);
        curDir.assign(nDir);
        phase.assign(1.0);
      });
    }

    // 2. Brush injection with a per-cell, per-frame random direction
    const sample = uMouseTex.sample(cellUv);
    const brush = sample.r.mul(activityUniform);


    const rand01 = mx_fractal_noise_float(cellUv.mul(10));
    const angle = rand01.mul(3.1415926);
    const randDir = vec2(cos(angle), sin(angle));

    If(brush.greaterThan(0.05), () => {
      curDir.assign(randDir);
      intensity.assign(max(intensity, brush));
      phase.assign(1.0);
    });

    // 3. Decay & backtrack flip
    intensity.assign(clamp(intensity.mul(uDecay), 0.0, 1.0));

    If(
      phase.greaterThan(0.0).and(intensity.lessThan(uBacktrackThreshold)),
      () => {
        phase.assign(-1.0);
      },
    );

    If(phase.lessThan(0.0), () => {
      intensity.assign(max(0.0, intensity.sub(uBacktrackRate)));
      If(intensity.lessThanEqual(0.0001), () => {
        curDir.assign(vec2(0.0, 0.0));
        phase.assign(1.0);
      });
    });

    dOut.element(i).assign(curDir);
    // iOut.element(i).assign(rand01);
    iOut.element(i).assign(intensity);
    pOut.element(i).assign(phase);
  })().compute(CELL_COUNT);

const computeStepA = makeFieldKernel(dirA, intA, phaseA, dirB, intB, phaseB);
const computeStepB = makeFieldKernel(dirB, intB, phaseB, dirA, intA, phaseA);

// 4. TSL Material Pattern reading from the latest ping-pong buffer
const material = new THREE.MeshBasicNodeMaterial();

const renderPattern = Fn(() => {
  const st = uv().toVar("st");

  const gx = clamp(int(st.x.mul(float(GRID_W))), int(0), int(GRID_W - 1));
  const gy = clamp(int(st.y.mul(float(GRID_H))), int(0), int(GRID_H - 1));
  const cellIndex = gy.mul(int(GRID_W)).add(gx);

  const useB = uBufferFlip.greaterThan(0.5);
  const cellDir = select(
    useB,
    dirB.element(cellIndex),
    dirA.element(cellIndex),
  ).toVar("cellDir");
  const sampledIntensity = clamp(
    select(useB, intB.element(cellIndex), intA.element(cellIndex)),
    0.0,
    1.0,
  ).toVar("sampledIntensity");

  const dirSq = dot(cellDir, cellDir).toVar("dirSq");
  const safeDir = select(
    dirSq.greaterThan(0.0001),
    normalize(cellDir),
    vec2(0.0, 0.0),
  );

  const dirX = clamp(safeDir.x.mul(0.5).add(0.5), 0.0, 1.0).mul(
    sampledIntensity,
  );
  const dirY = clamp(safeDir.y.mul(0.5).add(0.5), 0.0, 1.0).mul(
    sampledIntensity,
  );

  const r = max(sampledIntensity, dirX.mul(0.25));
  return vec4(r, 0,0, 1.0);
});

material.colorNode = renderPattern();

// 5. Full-screen Plane
const geometry = new THREE.PlaneGeometry(2, 2);
const plane = new THREE.Mesh(geometry, material);
scene.add(plane);

// 6. Resize Handling
window.addEventListener("resize", () => {
  const width = window.innerWidth;
  const height = window.innerHeight;
  renderer.setSize(width, height);
  uResolution.value.set(width, height);
});

// 7. Animation Loop
const clock = new THREE.Clock();
let swap = true;

renderer.init().then(async () => {
  await renderer.computeAsync(computeInit);

  const animate = () => {
    const dt = clock.getDelta();
    uTime.value = clock.getElapsedTime();

    MouseSystem.update(dt);

    if (swap) {
      renderer.compute(computeStepA);
      uBufferFlip.value = 1;
    } else {
      renderer.compute(computeStepB);
      uBufferFlip.value = 0;
    }
    swap = !swap;

    renderer.render(scene, camera);
  };

  renderer.setAnimationLoop(animate);
});
