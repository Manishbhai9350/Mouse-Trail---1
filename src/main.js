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
  texture,
  dot,
} from "three/tsl";
import { SetupMouseCanvas } from "./mouse";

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

const MouseSystem = SetupMouseCanvas();

// document.body.appendChild(MouseSystem.canvas)
// MouseSystem.canvas.classList.add("mouse-canvas")

// 2. Uniforms (using clean u-prefix convention)
const uTime = uniform(0);
const uResolution = uniform(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
);

const uMouseTex = texture(MouseSystem.texture);

const uMouse = uniform(new THREE.Vector2(0.5, 0.5));
const uMousePrev = uniform(new THREE.Vector2(0.5, 0.5));
const uMouseDelta = uniform(new THREE.Vector2(0, 0));

// Thin nib capture + outward growth + backtrack/shrink uniforms
const uRadius = uniform(0.025);
const uSpread = uniform(0.24);
const uDecay = uniform(0.006);
const uBacktrackThreshold = uniform(0.22);
const uBacktrackRate = uniform(0.032);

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

    // sampling neighbours
    const nLeft = toIndex(gx.sub(int(1)), gy);
    const nRight = toIndex(gx.add(int(1)), gy);
    const nDown = toIndex(gx, gy.sub(int(1)));
    const nUp = toIndex(gx, gy.add(int(1)));
    const nDownLeft = toIndex(gx.sub(int(1)), gy.sub(int(1)));
    const nDownRight = toIndex(gx.add(int(1)), gy.sub(int(1)));
    const nUpLeft = toIndex(gx.sub(int(1)), gy.add(int(1)));
    const nUpRight = toIndex(gx.add(int(1)), gy.add(int(1)));

    const brush = uMouseTex.sample(cellUv).r.toVar("brush");

    const currentDir = dIn.element(i);
    const intenstiy = iIn.element(i);
    const phase = pIn.element(i);

    // Direction comparison (guard zero-length delta)
    const speed = length(uMouseDelta).toVar("speed");
    const mouseDir = select(
      speed.greaterThan(0.0001),
      normalize(uMouseDelta),
      vec2(0.0, 0.0),
    ).toVar("mouseDir");

    const alignment = dot(mouseDir, currentDir).toVar("alignment");

    If(brush.greaterThan(0.05), () => {
      currentDir.assign(mouseDir);
      intenstiy.assign(max(intenstiy, brush));
      phase.assign(1.0);
    });

    dOut.element(i).assign(currentDir);
    iOut.element(i).assign(intenstiy.mul(.96));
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

  const sampledMouse = uMouseTex.sample(uv());
  const sampledIntenstiy = intB.element(cellIndex).toVar("intensity");

  return vec4(sampledIntenstiy,0.0, 0.0, 1.0);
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
let swap = true;

renderer.init().then(async () => {
  await renderer.computeAsync(computeInit);

  const animate = () => {
    uTime.value = clock.getElapsedTime();

    MouseSystem.update(clock.getDelta());

    uMousePrev.value.copy(uMouse.value);
    uMouse.value.copy(mouseTarget);
    uMouseDelta.value.subVectors(uMouse.value, uMousePrev.value);

    // Alternate A -> B and B -> A each frame
    if (swap) {
      renderer.compute(computeStepA);
    } else {
      renderer.compute(computeStepB);
    }
    swap = !swap;

    renderer.render(scene, camera);
  };

  renderer.setAnimationLoop(animate);
});
