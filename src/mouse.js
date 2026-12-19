import * as THREE from "three/webgpu";
import { uniform } from "three/tsl";
import { NormalizeObj } from "./utils";

export const SetupMouseCanvas = ({
  size = 512,
  radius = 100,
  smoothing = 14, // higher = snappier, lower = heavier lag
  radiusSmoothing = 10, // how fast radius expands/shrinks
  motionSensitivity = 1, // how quickly speed maps to max radius
  stopThreshold = 0.03, // normalized units/sec considered "stopped"
  fadeSpeed = 12, // how fast the stamp disappears when stopped
  invertY = true, // true when feeding UV-space shaders
  mouseUniform = uniform(new THREE.Vector2(0.5, 0.5)),
  tangentUniform = uniform(new THREE.Vector2(0, 0)),
  speedUniform = uniform(0),
  activityUniform = uniform(0),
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
  let direction = { x: 0, y: 0 };
  let hasMoved = false;

  const baseRadius = radius / 3;
  const activeRadius = (radius / 2) * 1.1; // 0.55 * radius
  let currentRadius = baseRadius;
  let smoothedSpeed = 0;
  let activity = 0;
  let wasCleared = true;

  let prevPx = null;
  let prevPy = null;

  const toByte = (v) =>
    Math.round(Math.max(0, Math.min(1, v * 0.5 + 0.5)) * 255);

  // R = brush mask, G = tangent.x packed [0..255], B = tangent.y packed [0..255]
  const drawTangentStamp = (x, y, r, alpha, tangX, tangY) => {
    const len = Math.hypot(tangX, tangY);
    const nx = len > 1e-5 ? tangX / len : 0;
    const ny = len > 1e-5 ? tangY / len : 0;

    const gByte = toByte(nx);
    const bByte = toByte(ny);

    const drawLayer = (layerRadius, strength) => {
      const rByte = Math.round(
        Math.max(0, Math.min(1, strength * alpha)) * 255,
      );
      ctx.save();
      ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
      ctx.fillStyle = `rgb(${rByte}, ${gByte}, ${bByte})`;
      ctx.beginPath();
      ctx.arc(x, y, layerRadius, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };

    // Soft rim + hard core while keeping G,B tangent vectors un-corrupted
    drawLayer(r, 0.35);
    drawLayer(r * 0.9, 1.0);
  };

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

    // const posAlpha = 1 - Math.exp(-smoothing * clampedDt);
    const posAlpha = .07;
    current.x += (target.x - current.x) * posAlpha;
    current.y += (target.y - current.y) * posAlpha;

    const dxNorm = current.x - prev.x;
    const dyNorm = current.y - prev.y;
    const instantSpeed = Math.hypot(dxNorm, dyNorm) / safeDt;
    const speedAlpha = 1 - Math.exp(-12 * clampedDt);
    smoothedSpeed += (instantSpeed - smoothedSpeed) * speedAlpha;

    const isMoving = smoothedSpeed > stopThreshold;
    const targetActivity = isMoving ? 1 : 0;
    const actAlpha = 1 - Math.exp(-fadeSpeed * clampedDt);
    activity += (targetActivity - activity) * actAlpha;

    const tangY = invertY ? -dyNorm : dyNorm;
    const tangLen = Math.hypot(dxNorm, tangY);
    if (tangLen > 1e-6) {
      direction = NormalizeObj({ x: dxNorm, y: tangY });
    }

    const uvY = invertY ? 1 - current.y : current.y;
    mouseUniform.value.set(current.x, uvY);
    tangentUniform.value.set(direction.x, direction.y);
    speedUniform.value = smoothedSpeed;
    activityUniform.value = activity;

    const speedNorm = Math.min(1, smoothedSpeed * motionSensitivity);
    const targetRadius = baseRadius + (activeRadius - baseRadius) * speedNorm;
    const radAlpha = 1 - Math.exp(-radiusSmoothing * clampedDt);
    currentRadius += (targetRadius - currentRadius) * radAlpha;

    ctx.clearRect(0, 0, size, size);

    if (!hasMoved || activity <= 0.01) {
      activity = 0;
      activityUniform.value = 0;
      prevPx = null;
      prevPy = null;
      if (!wasCleared) {
        texture.needsUpdate = true;
        wasCleared = true;
      }
      return;
    }

    wasCleared = false;

    const px = current.x * size;
    const py = uvY * size;

    if (prevPx !== null && prevPy !== null) {
      const dx = px - prevPx;
      const dy = py - prevPy;
      const dist = Math.hypot(dx, dy);

      const fastThreshold = currentRadius * 0.35;
      if (dist > fastThreshold) {
        const stepSize = Math.max(1, currentRadius * 0.25);
        const steps = Math.min(32, Math.ceil(dist / stepSize));

        for (let s = 1; s < steps; s++) {
          const t = s / steps;
          const sx = prevPx + dx * t;
          const sy = prevPy + dy * t;
          drawTangentStamp(sx, sy, currentRadius, activity, dx, dy);
        }
      }
    }

    drawTangentStamp(
      px,
      py,
      currentRadius,
      activity,
      direction.x,
      direction.y,
    );
    prevPx = px;
    prevPy = py;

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
    direction,
    mouseUniform,
    tangentUniform,
    speedUniform,
    activityUniform,
    update,
    discard,
  };
};
