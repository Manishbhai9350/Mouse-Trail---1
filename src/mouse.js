import * as THREE from "three/webgpu";

export const SetupMouseCanvas = ({
  size = 512,
  radius = 48,
  smoothing = 14, // higher = snappier, lower = heavier lag
  radiusSmoothing = 10, // how fast radius expands/shrinks
  motionSensitivity = 0.65, // how quickly movement hits max radius
  invertY = true, // true when feeding UV-space shaders
} = {}) => {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;

  const ctx = canvas.getContext("2d");
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;

  const current = { x: 0.5, y: 0.5 };
  const prev = { x: 0.5, y: 0.5 };
  const target = { x: 0.5, y: 0.5 };
  let hasMoved = false;

  const baseRadius = radius / 3;
  const activeRadius = (radius / 2) * 1.1; // 0.55 * radius
  let currentRadius = baseRadius;

  const onMouseMove = (e) => {
    const nx = e.clientX / Math.max(1, window.innerWidth);
    const ny = e.clientY / Math.max(1, window.innerHeight);

    target.x = Math.min(1, Math.max(0, nx));
    target.y = Math.min(1, Math.max(0, ny));

    if (!hasMoved) {
      current.x = target.x;
      current.y = target.y;
      prev.x = target.x;
      prev.y = target.y;
      hasMoved = true;
    }

    target.y = 1 - target.y;
  };

  window.addEventListener("mousemove", onMouseMove, { passive: true });

  const update = (dt = 1 / 60) => {
    const safeDt = Math.max(dt, 1 / 240);
    const clampedDt = Math.min(safeDt, 0.05);

    prev.x = current.x;
    prev.y = current.y;

    // Frame-rate independent easing for pointer
    const posAlpha = 1 - Math.exp(-smoothing * clampedDt);
    current.x += (target.x - current.x) * posAlpha;
    current.y += (target.y - current.y) * posAlpha;

    // Speed-driven radius: 1/3 at rest -> (1/2) * 1.1 when moving
    const speed = Math.hypot(current.x - prev.x, current.y - prev.y) / safeDt;
    const motionFactor = Math.min(1, speed * motionSensitivity);
    const targetRadius =
      baseRadius + (activeRadius - baseRadius) * motionFactor;

    const radAlpha = 1 - Math.exp(-radiusSmoothing * clampedDt);
    currentRadius += (targetRadius - currentRadius) * radAlpha;

    const px = current.x * size;
    const py = (invertY ? 1 - current.y : current.y) * size;

    ctx.clearRect(0, 0, size, size);

    if (!hasMoved) return;

    // Hard plateau up to 90% of currentRadius, gentle falloff from 0.9 -> 1.0
    const grad = ctx.createRadialGradient(px, py, 0, px, py, currentRadius);
    grad.addColorStop(0, "rgba(255, 255, 255, 1)");
    grad.addColorStop(0.9, "rgba(255, 255, 255, 1)");
    grad.addColorStop(0.95, "rgba(255, 255, 255, 0.35)");
    grad.addColorStop(1, "rgba(255, 255, 255, 0)");

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(px, py, currentRadius, 0, Math.PI * 2);
    ctx.fill();

    texture.needsUpdate = true;
  };

  const discard = () => {
    window.removeEventListener("mousemove", onMouseMove);
    texture.dispose();
  };

  return {
    canvas,
    texture,
    current,
    prev,
    update,
    discard,
  };
};
