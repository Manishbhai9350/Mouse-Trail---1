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
  max,
  clamp,
  select,
  sin,
  cos,
  If,
  instancedArray,
  instanceIndex,
  texture,
  dot,
  normalize,
  mx_fractal_noise_float,
  mix,
  smoothstep,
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

const tLoader = new THREE.TextureLoader();

const jungleAmbient = tLoader.load("/jungle_ambient.png");
const jungleDiffuse = tLoader.load("/jungle_diffuse.png");

jungleAmbient.colorSpace = jungleDiffuse.colorSpace = THREE.SRGBColorSpace;

const JungleAmbientTex = texture(jungleAmbient);
const JungleDiffuseTex = texture(jungleDiffuse);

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

// phase: +1 = growing/active, 0 = holding, -1 = backtracking/refilling mask
const phaseA = instancedArray(CELL_COUNT, "float");
const phaseB = instancedArray(CELL_COUNT, "float");

// Tracks how long a cell has been active without brush contact
const ageA = instancedArray(CELL_COUNT, "float");
const ageB = instancedArray(CELL_COUNT, "float");

const computeInit = Fn(() => {
  const i = instanceIndex;

  dirA.element(i).assign(vec2(0.0, 0.0));
  dirB.element(i).assign(vec2(0.0, 0.0));

  intA.element(i).assign(0.0);
  intB.element(i).assign(0.0);

  phaseA.element(i).assign(1.0);
  phaseB.element(i).assign(1.0);

  ageA.element(i).assign(0.0);
  ageB.element(i).assign(0.0);
})().compute(CELL_COUNT);

// Energy lost when pulling from a neighbor (cand = nInt * (1 - uStepLoss))
const uStepLoss = uniform(0.2);
// Min dot(nDir, toMe) required to pull from a neighbor
const uAlignThresh = uniform(0.98);
// Seconds before an un-brushed cell starts backtracking
const uRetractDelay = uniform(0.6);
// Fixed amount subtracted per step while backtracking (phase < 0)
const uBacktrackRate = uniform(0.04);

// Builds one ping-pong pass reading from (*In) and writing to (*Out)
const makeFieldKernel = (dIn, iIn, pIn, aIn, dOut, iOut, pOut, aOut) =>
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
    const age = aIn.element(i).toVar("age");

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
        age.assign(0.0);
      });
    }

    // 2. Brush injection (no multiplicative decay)
    const sample = uMouseTex.sample(cellUv);
    const brush = sample.r.mul(activityUniform);

    const rand01 = mx_fractal_noise_float(cellUv.mul(10.0));
    const angle = rand01.mul(3.1415926 * 0.5);
    const randDir = vec2(cos(angle), sin(angle));

    const hitBrush = brush.greaterThan(0.05);
    If(hitBrush, () => {
      curDir.assign(randDir);
      intensity.assign(max(intensity, brush));
      phase.assign(1.0);
      age.assign(0.0);
    });

    // 3. No decay: hold for uRetractDelay, then backtrack back to 0
    If(hitBrush.not().and(intensity.greaterThan(0.0001)), () => {
      age.addAssign(float(1.0 / 60.0));

      If(phase.greaterThan(0.0).and(age.greaterThan(uRetractDelay)), () => {
        phase.assign(-1.0);
      });

      If(phase.lessThan(0.0), () => {
        intensity.assign(max(0.0, intensity.sub(uBacktrackRate)));
        If(intensity.lessThanEqual(0.0001), () => {
          intensity.assign(0.0);
          curDir.assign(vec2(0.0, 0.0));
          phase.assign(1.0);
          age.assign(0.0);
        });
      });
    });

    dOut.element(i).assign(curDir);
    iOut.element(i).assign(intensity);
    pOut.element(i).assign(phase);
    aOut.element(i).assign(age);
  })().compute(CELL_COUNT);

const computeStepA = makeFieldKernel(
  dirA,
  intA,
  phaseA,
  ageA,
  dirB,
  intB,
  phaseB,
  ageB,
);
const computeStepB = makeFieldKernel(
  dirB,
  intB,
  phaseB,
  ageB,
  dirA,
  intA,
  phaseA,
  ageA,
);

// 4. TSL Material Pattern reading from the latest ping-pong buffer
const material = new THREE.MeshBasicNodeMaterial();

const renderPattern = Fn(() => {
  const st = uv().toVar("st");

  const gx = clamp(int(st.x.mul(float(GRID_W))), int(0), int(GRID_W - 1));
  const gy = clamp(int(st.y.mul(float(GRID_H))), int(0), int(GRID_H - 1));
  const cellIndex = gy.mul(int(GRID_W)).add(gx);

  const useB = uBufferFlip.greaterThan(0.5);
  const sampledIntensity = clamp(
    select(useB, intB.element(cellIndex), intA.element(cellIndex)),
    0.0,
    1.0,
  ).toVar("sampledIntensity");

  const jungleAmb = JungleAmbientTex.sample(st);
  const jungleDiff = JungleDiffuseTex.sample(st);

  // 0 = ambient mask (default), 1 = revealed diffuse trail
  const revealMask = smoothstep(0.0, 0.2, sampledIntensity);

  return vec4(
    mix(jungleAmb.rgb, jungleDiff.rgb, revealMask),
    mix(jungleAmb.a, jungleDiff.a, revealMask),
  );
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
