/**
 * Perceptual colormap lookup tables (matching Matplotlib) and fast Marching Squares contour extractor.
 *
 * Global context:
 *   Powers zero-dependency 60 FPS HTML5 Canvas rendering in `site/steering_lab.js`
 *   so every fluid field, diverging difference map, Red/Cyan ghost overlay, and
 *   unsteered-vs-steered contour line matches the publication figures faithfully.
 */

function buildLut(stops) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(s1[0] - s0[0], 1e-6);
    const f = Math.min(1, Math.max(0, (t - s0[0]) / span));
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
  }
  return lut;
}

export const COLORMAPS = {
  // Exact ColorBrewer / Matplotlib RdBu_r anchor stops (Blue = negative, White = 0, Red = positive)
  RdBu_r: buildLut([
    [0.0, 5, 48, 97],
    [0.125, 33, 102, 172],
    [0.25, 67, 147, 195],
    [0.375, 146, 197, 222],
    [0.5, 247, 247, 247],
    [0.625, 244, 165, 130],
    [0.75, 214, 96, 77],
    [0.875, 178, 24, 43],
    [1.0, 103, 0, 31],
  ]),
  inferno: buildLut([
    [0.0, 0, 0, 4],
    [0.14, 27, 12, 65],
    [0.28, 74, 12, 107],
    [0.43, 120, 28, 109],
    [0.57, 165, 44, 96],
    [0.71, 207, 68, 70],
    [0.85, 237, 105, 37],
    [0.93, 251, 155, 6],
    [1.0, 252, 255, 164],
  ]),
  magma: buildLut([
    [0.0, 0, 0, 4],
    [0.14, 24, 15, 61],
    [0.28, 68, 15, 118],
    [0.43, 114, 31, 129],
    [0.57, 158, 47, 127],
    [0.71, 205, 64, 113],
    [0.85, 241, 96, 93],
    [0.93, 253, 150, 104],
    [1.0, 252, 253, 191],
  ]),
  viridis: buildLut([
    [0.0, 68, 1, 84],
    [0.2, 59, 82, 139],
    [0.4, 33, 145, 140],
    [0.6, 53, 183, 121],
    [0.8, 144, 215, 67],
    [1.0, 253, 231, 37],
  ]),
};

export function getColormapLut(name) {
  return COLORMAPS[name] || COLORMAPS.RdBu_r;
}

export function colormapCssGradient(name) {
  const lut = getColormapLut(name);
  const stops = [];
  for (let i = 0; i <= 10; i++) {
    const idx = Math.round((i / 10) * 255) * 3;
    stops.push(`rgb(${lut[idx]},${lut[idx + 1]},${lut[idx + 2]}) ${i * 10}%`);
  }
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}

/**
 * Render a `(ny, nx)` Float32 field (`y=0` at bottom) into an RGBA `ImageData` buffer
 * (`row 0` at top of canvas, flipping Y to match `origin="lower"`).
 */
export function renderScalarToImageData(imgData, field, nx, ny, vmin, vmax, cmapName, noiseThreshold = 0.0) {
  const lut = getColormapLut(cmapName);
  const dst = imgData.data;
  const span = Math.max(vmax - vmin, 1e-8);
  const invSpan = 255.0 / span;

  for (let y = 0; y < ny; y++) {
    const srcRow = (ny - 1 - y) * nx;
    const dstRow = y * nx * 4;
    for (let x = 0; x < nx; x++) {
      const val = field[srcRow + x];
      const di = dstRow + x * 4;
      if (noiseThreshold > 0 && Math.abs(val) < noiseThreshold) {
        // Subtle neutral dark slate background when noise floor filters tiny background ripples.
        dst[di] = 24;
        dst[di + 1] = 33;
        dst[di + 2] = 52;
        dst[di + 3] = 255;
        continue;
      }
      let ci = Math.round((val - vmin) * invSpan);
      if (ci < 0) ci = 0;
      else if (ci > 255) ci = 255;
      const li = ci * 3;
      dst[di] = lut[li];
      dst[di + 1] = lut[li + 1];
      dst[di + 2] = lut[li + 2];
      dst[di + 3] = 255;
    }
  }
}

/**
 * Render a Dual-Channel Ghost / Onion-Skin Overlay directly combining Unsteered (cool cyan)
 * and Steered (warm coral/orange). Identical pixels turn balanced silver-gray while any
 * pixel changed or displaced by steering glows vividly coral (steered > base) or cyan (steered < base)!
 */
export function renderGhostOverlayToImageData(imgData, baseField, steeredField, nx, ny, vmin, vmax, blendWeight = 0.5) {
  const dst = imgData.data;
  const span = Math.max(vmax - vmin, 1e-8);
  const wSteer = Math.min(1, Math.max(0, blendWeight));
  const wBase = 1.0 - wSteer;

  for (let y = 0; y < ny; y++) {
    const srcRow = (ny - 1 - y) * nx;
    const dstRow = y * nx * 4;
    for (let x = 0; x < nx; x++) {
      const b = Math.min(1, Math.max(0, (baseField[srcRow + x] - vmin) / span));
      const s = Math.min(1, Math.max(0, (steeredField[srcRow + x] - vmin) / span));
      // Amplify local discrepancy slightly so subtle shifts pop cleanly as coral vs cyan halos!
      const diff = s - b;
      const boost = Math.tanh(diff * 4.5);
      const baseLum = (wBase * b + wSteer * s) * 210 + 22;

      // Positive shift -> warm coral/amber; Negative shift -> bright cyan; Zero shift -> clean neutral gray!
      let r = baseLum + (boost > 0 ? boost * 145 : boost * 95);
      let g = baseLum + (boost > 0 ? boost * 42 : -boost * 55);
      let bl = baseLum + (boost > 0 ? -boost * 105 : -boost * 150);

      const di = dstRow + x * 4;
      dst[di] = Math.min(255, Math.max(0, Math.round(r)));
      dst[di + 1] = Math.min(255, Math.max(0, Math.round(g)));
      dst[di + 2] = Math.min(255, Math.max(0, Math.round(bl)));
      dst[di + 3] = 255;
    }
  }
}

/**
 * Fast Marching Squares 2D contour segment extractor in normalized `[0, 1] x [0, 1]` canvas space
 * (`cy=0` at top, matching flipped `origin="lower"` display).
 */
export function extractContourSegments(field, nx, ny, level) {
  const segs = [];
  const interp = (a, b) => {
    const d = b - a;
    if (Math.abs(d) < 1e-9) return 0.5;
    const t = (level - a) / d;
    return t < 0 ? 0 : t > 1 ? 1 : t;
  };

  for (let y = 0; y < ny - 1; y++) {
    const r0 = y * nx;
    const r1 = (y + 1) * nx;
    for (let x = 0; x < nx - 1; x++) {
      const v00 = field[r0 + x];
      const v10 = field[r0 + x + 1];
      const v11 = field[r1 + x + 1];
      const v01 = field[r1 + x];

      const idx =
        (v00 >= level ? 1 : 0) |
        (v10 >= level ? 2 : 0) |
        (v11 >= level ? 4 : 0) |
        (v01 >= level ? 8 : 0);
      if (idx === 0 || idx === 15) continue;

      // Edge intersection points in data `(x, y)` coordinates
      const eBottom = [x + interp(v00, v10), y];
      const eRight = [x + 1, y + interp(v10, v11)];
      const eTop = [x + interp(v01, v11), y + 1];
      const eLeft = [x, y + interp(v00, v01)];

      const pushSeg = (p, q) => {
        segs.push(
          (p[0] + 0.5) / nx,
          1.0 - (p[1] + 0.5) / ny,
          (q[0] + 0.5) / nx,
          1.0 - (q[1] + 0.5) / ny
        );
      };

      switch (idx) {
        case 1:
        case 14:
          pushSeg(eLeft, eBottom);
          break;
        case 2:
        case 13:
          pushSeg(eBottom, eRight);
          break;
        case 3:
        case 12:
          pushSeg(eLeft, eRight);
          break;
        case 4:
        case 11:
          pushSeg(eRight, eTop);
          break;
        case 5:
          pushSeg(eLeft, eTop);
          pushSeg(eBottom, eRight);
          break;
        case 6:
        case 9:
          pushSeg(eBottom, eTop);
          break;
        case 7:
        case 8:
          pushSeg(eLeft, eTop);
          break;
        case 10:
          pushSeg(eLeft, eBottom);
          pushSeg(eRight, eTop);
          break;
      }
    }
  }
  return segs;
}
