import { Matrix2, Matrix3 } from "three";

export const NormalizeObj = (obj = { x: 0, y: 0 }) => {
  const mag = Math.pow(Math.pow(obj.x, 2) + Math.pow(obj.y, 2), 0.5);

  return {
    x: obj.x / mag,
    y: obj.y / mag,
  };
};

export const RotateVec2 = (x, y, angle) => {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return {
    x: x * c - y * s,
    y: x * s + y * c,
  };
};
