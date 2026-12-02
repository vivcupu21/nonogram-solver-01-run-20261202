// SPDX-License-Identifier: MIT
// Nonogram solver: exact line solving by forward/backward placement DP,
// propagation to a fixed point, single-cell probing, and depth-first search
// over the most constrained line. Work is budgeted in line solves, never in
// wall-clock time, so two runs on one set write the same bytes.
//
// Usage: node main.ts — reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR),
// writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR) for i001..i010.

import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- work budget: counted in line solves, shared across the whole set. ---
// A line solve is the unit of work; nothing here reads the clock, so the
// search tree (and therefore the output) is identical on every run.
const work = { used: 0, limit: 900000 };
const spent = (n) => {
  work.used += n;
  return work.used <= work.limit;
};

// --- reusable scratch for one line analysis (never re-entered). ---
let SCRATCH_L = 0;
let fwd = new Uint8Array(0);
let bwd = new Uint8Array(0);
let cntF = new Float64Array(0);
let cntB = new Float64Array(0);
let preE = new Int32Array(0);
let preF = new Int32Array(0);
let mark = new Int32Array(0);

function ensureScratch(L, k) {
  const need = (k + 1) * (L + 2) + 16;
  if (SCRATCH_L < L || fwd.length < need) {
    SCRATCH_L = L;
    fwd = new Uint8Array(need);
    bwd = new Uint8Array(need);
    cntF = new Float64Array(need);
    cntB = new Float64Array(need);
    preE = new Int32Array(L + 2);
    preF = new Int32Array(L + 2);
    mark = new Int32Array(L + 2);
  }
}

const CAP = 1e15; // placement counts saturate here; only ratios matter.
const capAdd = (a, b) => {
  const s = a + b;
  return s >= CAP ? CAP : s;
};

/**
 * Analyse one line against its clue.
 * Returns null when no placement fits, else { out, fill, empty }:
 *   out[c]   the value every placement agrees on (UNKNOWN when they differ)
 *   fill[c]  number of placements (capped) with cell c filled
 *   empty[c] number of placements (capped) with cell c empty
 * `fill`/`empty` are Float64Arrays of length L (scratch, overwritten per call).
 */
function analyzeLine(line, clue, out) {
  // Every analysis costs 1 unit of work, whoever calls it, so the work
  // budget bounds the wall time too. A null return is a contradiction,
  // or the budget running out (callers tell them apart by work.used).
  if (!spent(1)) return null;
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  // Boundary values the DP loops never write (stale scratch otherwise):
  // no block fits in an empty prefix, no block fits past the end.
  preE[0] = 0;
  preF[0] = 0;
  for (let j = 1; j <= k; j++) {
    fwd[j * (L + 1)] = 0;
    cntF[j * (L + 1)] = 0;
  }
  for (let j = 0; j < k; j++) {
    bwd[j * (L + 2) + L] = 0;
    cntB[j * (L + 2) + L] = 0;
  }
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;

  // fwd[j*W1+i]: blocks 0..j-1 fit in [0, i). cntF counts the placements.
  for (let i = 0; i <= L; i++) {
    const ok = noFilled(0, i);
    fwd[i] = ok ? 1 : 0;
    cntF[i] = ok ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      let n = 0;
      if (line[i - 1] !== FILLED && fwd[j * W1 + i - 1] === 1) {
        ok = 1;
        n = cntF[j * W1 + i - 1];
      }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let before = 0;
        if (j === 1) before = cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) before = cntF[(j - 1) * W1 + s - 1];
        if (before > 0) {
          ok = 1;
          n = capAdd(n, before);
        }
      }
      fwd[j * W1 + i] = ok;
      cntF[j * W1 + i] = n;
    }
  }
  if (fwd[k * W1 + L] !== 1) return null;

  // bwd[j*W2+i]: blocks j..k-1 fit in [i, L). cntB counts the placements.
  for (let i = 0; i <= L; i++) {
    const ok = noFilled(i, L);
    bwd[k * W2 + i] = ok ? 1 : 0;
    cntB[k * W2 + i] = ok ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      let n = 0;
      if (line[i] !== FILLED && bwd[j * W2 + i + 1] === 1) {
        ok = 1;
        n = cntB[j * W2 + i + 1];
      }
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        let after = 0;
        if (j === k - 1) after = cntB[k * W2 + e];
        else if (e < L && line[e] !== FILLED) after = cntB[(j + 1) * W2 + e + 1];
        if (after > 0) {
          ok = 1;
          n = capAdd(n, after);
        }
      }
      bwd[j * W2 + i] = ok;
      cntB[j * W2 + i] = n;
    }
  }

  // Per-cell possibilities.
  for (let c = 0; c <= L; c++) mark[c] = 0;
  const fillWays = new Float64Array(L);
  const emptyWays = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = capAdd(e, cntF[j * W1 + c] * cntB[j * W2 + c + 1]);
      }
    }
    emptyWays[c] = e;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let before = 0;
      if (j === 0) before = cntF[s];
      else if (s >= 1 && line[s - 1] !== FILLED) before = cntF[j * W1 + s - 1];
      if (before === 0) continue;
      const e = s + len;
      let after = 0;
      if (j === k - 1) after = cntB[k * W2 + e];
      else if (e < L && line[e] !== FILLED) after = cntB[(j + 1) * W2 + e + 1];
      if (after === 0) continue;
      const ways = before * after >= CAP ? CAP : before * after;
      for (let c = s; c < e; c++) fillWays[c] = capAdd(fillWays[c], ways);
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0 || line[c] === FILLED;
    const e = emptyWays[c] > 0;
    if (!f && !e) return null;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    if (line[c] === FILLED) {
      fillWays[c] = cntF[k * W1 + L];
      emptyWays[c] = 0;
    }
  }
  return { out, fill: fillWays, empty: emptyWays, total: cntF[k * W1 + L] };
}

/**
 * One line solved exactly. Returns false on contradiction.
 * Counts 1 unit of work; callers check the budget.
 */
function solveLine(line, clue, out) {
  return analyzeLine(line, clue, out) !== null;
}

// --- puzzle ---------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function verifyAll(puz, grid) {
  const { width: W, height: H } = puz;
  const clueOf = (cells) => {
    const out = [];
    let n = 0;
    for (const c of cells) {
      if (c === FILLED) n++;
      else if (n > 0) {
        out.push(n);
        n = 0;
      }
    }
    if (n > 0) out.push(n);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), puz.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), puz.cols[x])) return false;
  }
  return true;
}

/**
 * Propagate one grid to a fixed point.
 * dR/dC are dirty flags (null = every line dirty). Returns
 * 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
function propagate(puz, grid, dR, dC) {
  const { width: W, height: H } = puz;
  const rowDirty = dR ?? new Uint8Array(H).fill(1);
  const colDirty = dC ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (!solveLine(rowBuf, puz.rows[y], rowOut)) {
        return work.used > work.limit ? 'budget' : 'contradiction';
      }
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (!solveLine(colBuf, puz.cols[x], colOut)) {
        return work.used > work.limit ? 'budget' : 'contradiction';
      }
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyAll(puz, grid) ? 'solved' : 'contradiction';
}

// --- probing --------------------------------------------------------------

// One trial: set cell, propagate on a copy (dirty lines seeded from the
// cell; the base grid is at a fixed point). Shares the puzzle work budget.
function trial(puz, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puz;
  const dR = new Uint8Array(H);
  const dC = new Uint8Array(W);
  dR[(cell / W) | 0] = 1;
  dC[cell % W] = 1;
  return { grid: g, status: propagate(puz, g, dR, dC) };
}

/**
 * Full probing: every unknown cell tried both ways; a value that
 * contradicts is ruled out, cells both trials agree on are set.
 * Spends at most `budget` work units of its own. Mutates grid.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
function probe(puz, grid, budget) {
  const startUsed = work.used;
  for (let pass = 0; pass < 20; pass++) {
    if (work.used - startUsed > budget) return 'stuck';
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) return verifyAll(puz, grid) ? 'solved' : 'contradiction';
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.used - startUsed > budget) return 'stuck';
      const a = trial(puz, grid, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (a.status === 'budget') return 'budget';
      const b = trial(puz, grid, cell, EMPTY);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (b.status === 'budget') return 'budget';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const st = propagate(puz, grid, null, null);
        if (st === 'solved') return 'solved';
        if (st === 'contradiction') return 'contradiction';
        if (st === 'budget') return 'budget';
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// --- belief propagation ---------------------------------------------------

// Per-cell filled probability: each line's placement counts give a row
// estimate and a column estimate; the two are combined as independent
// evidence. Also returns the most confident unknown cell for branching.
// Returns null on contradiction (or budget; tell apart by work.used).
function marginals(puz, grid) {
  const { width: W, height: H } = puz;
  const p = new Float64Array(W * H);
  const rowP = new Float64Array(W * H);
  const rowTmp = new Int8Array(W);
  const colTmp = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowTmp[x] = grid[y * W + x];
    const an = analyzeLine(rowTmp, puz.rows[y], new Int8Array(W));
    if (!an) return null;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      const tot = an.fill[x] + an.empty[x];
      rowP[y * W + x] = tot > 0 ? an.fill[x] / tot : 0.5;
    }
  }
  let bestCell = -1;
  let bestConf = -1;
  let bestP = 0.5;
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colTmp[y] = grid[y * W + x];
    const an = analyzeLine(colTmp, puz.cols[x], new Int8Array(H));
    if (!an) return null;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      const tot = an.fill[y] + an.empty[y];
      const pc = tot > 0 ? an.fill[y] / tot : 0.5;
      const pr = rowP[i];
      const num = pr * pc;
      const den = num + (1 - pr) * (1 - pc);
      const cp = den > 0 ? num / den : 0.5;
      p[i] = cp;
      const conf = Math.max(cp, 1 - cp);
      if (conf > bestConf) {
        bestConf = conf;
        bestCell = i;
        bestP = cp;
      }
    }
  }
  return { p, bestCell, bestP, bestConf };
}

// --- belief propagation ---------------------------------------------------
// Scratch for the weighted line DP (separate from the boolean DP above).
let wL = 0;
let wFwd = new Float64Array(0);
let wBwd = new Float64Array(0);
let wPreA = new Float64Array(0);
let wPreB = new Float64Array(0);
let wZA = new Int32Array(0);
let wZB = new Int32Array(0);
let wA = new Float64Array(0);
let wB = new Float64Array(0);

function ensureWScratch(L, k) {
  const need = (k + 1) * (L + 2) + 16;
  if (wL < L || wFwd.length < need) {
    wL = L;
    wFwd = new Float64Array(need);
    wBwd = new Float64Array(need);
    wPreA = new Float64Array(L + 2);
    wPreB = new Float64Array(L + 2);
    wZA = new Int32Array(L + 2);
    wZB = new Int32Array(L + 2);
    wA = new Float64Array(L + 1);
    wB = new Float64Array(L + 1);
  }
}

/**
 * Weighted line analysis: per-cell filled/empty marginals under the line
 * constraint, weighted by incoming beliefs q (one per cell). Known cells
 * take weight 1 on their value and 0 on the other. Writes into fill/empty
 * (Float64Arrays of length L) and returns the total placement weight, or 0
 * when no placement fits (or the work budget ran out). Costs 3 work units.
 */
function weightedLine(line, q, clue, fill, empty) {
  if (!spent(3)) return 0;
  const L = line.length;
  const k = clue.length;
  ensureWScratch(L, k);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      wA[c] = 1;
      wB[c] = 0;
    } else if (line[c] === EMPTY) {
      wA[c] = 0;
      wB[c] = 1;
    } else {
      const qq = q[c] < 0.001 ? 0.001 : q[c] > 0.999 ? 0.999 : q[c];
      wA[c] = qq;
      wB[c] = 1 - qq;
    }
  }
  wPreA[0] = 1;
  wPreB[0] = 1;
  for (let i = 0; i < L; i++) {
    wZA[i + 1] = wZA[i] + (wA[i] === 0 ? 1 : 0);
    wPreA[i + 1] = wPreA[i] * (wA[i] === 0 ? 1 : wA[i]);
    wZB[i + 1] = wZB[i] + (wB[i] === 0 ? 1 : 0);
    wPreB[i + 1] = wPreB[i] * (wB[i] === 0 ? 1 : wB[i]);
  }
  const prodA = (s, e) => (wZA[e] - wZA[s] > 0 ? 0 : wPreA[e] / wPreA[s]);
  const prodB = (s, e) => (wZB[e] - wZB[s] > 0 ? 0 : wPreB[e] / wPreB[s]);
  const W1 = L + 1;
  const W2 = L + 2;
  for (let j = 1; j <= k; j++) wFwd[j * W1] = 0;
  for (let j = 0; j < k; j++) wBwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) wFwd[i] = prodB(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = wFwd[j * W1 + i - 1] * wB[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bw = prodA(s, i);
        if (bw > 0) {
          const left = j === 1 ? wFwd[s] : s >= 1 ? wFwd[(j - 1) * W1 + s - 1] * wB[s - 1] : 0;
          v += left * bw;
        }
      }
      wFwd[j * W1 + i] = v;
    }
  }
  const total = wFwd[k * W1 + L];
  if (!(total > 0)) return 0;
  for (let i = 0; i <= L; i++) wBwd[k * W2 + i] = prodB(i, L);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = wBwd[j * W2 + i + 1] * wB[i];
      const e = i + len;
      if (e <= L) {
        const bw = prodA(i, e);
        if (bw > 0) {
          const right = j === k - 1 ? wBwd[k * W2 + e] : e < L ? wBwd[(j + 1) * W2 + e + 1] * wB[e] : 0;
          v += bw * right;
        }
      }
      wBwd[j * W2 + i] = v;
    }
  }
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const bw = prodA(s, s + len);
      if (bw === 0) continue;
      let left;
      if (j === 0) left = wFwd[s];
      else {
        if (s < 1) continue;
        left = wFwd[j * W1 + s - 1] * wB[s - 1];
      }
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = wBwd[k * W2 + e];
      else {
        if (e >= L) continue;
        right = wBwd[(j + 1) * W2 + e + 1] * wB[e];
      }
      if (right === 0) continue;
      const w = left * bw * right;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    fill[c] = run;
    let ew = 0;
    for (let j = 0; j <= k; j++) ew += wFwd[j * W1 + c] * wB[c] * wBwd[j * W2 + c + 1];
    empty[c] = ew;
  }
  return total;
}

/**
 * Loopy belief propagation: a few damped rounds of line messages, combined
 * into per-cell beliefs. Few rounds are best: more rounds over-polarise on
 * these dense graphs. Messages may be warm-started from a parent node's
 * (initR/initC); the returned messages are passed to the children.
 * Returns { p, bestCell, bestP, bestConf, rowMsg, colMsg } or null.
 */
function bpBeliefs(puz, grid, iters) {
  const { width: W, height: H } = puz;
  const n = W * H;
  const rowMsg = new Float64Array(n).fill(0.5);
  const colMsg = new Float64Array(n).fill(0.5);
  const belief = new Float64Array(n).fill(0.5);
  for (let i = 0; i < n; i++) {
    if (grid[i] === FILLED) belief[i] = 1;
    else if (grid[i] === EMPTY) belief[i] = 0;
  }
  const q = new Float64Array(Math.max(W, H));
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  const rowFill = new Float64Array(W);
  const rowEmpty = new Float64Array(W);
  const colFill = new Float64Array(H);
  const colEmpty = new Float64Array(H);
  for (let it = 0; it < iters; it++) {
    const newRow = new Float64Array(n);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        rowLine[x] = grid[y * W + x];
        q[x] = colMsg[y * W + x];
      }
      if (!weightedLine(rowLine, q, puz.rows[y], rowFill, rowEmpty)) return null;
      for (let x = 0; x < W; x++) {
        const tot = rowFill[x] + rowEmpty[x];
        newRow[y * W + x] = tot > 0 ? rowFill[x] / tot : 0.5;
      }
    }
    const newCol = new Float64Array(n);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        colLine[y] = grid[y * W + x];
        q[y] = rowMsg[y * W + x];
      }
      if (!weightedLine(colLine, q, puz.cols[x], colFill, colEmpty)) return null;
      for (let y = 0; y < H; y++) {
        const tot = colFill[y] + colEmpty[y];
        newCol[y * W + x] = tot > 0 ? colFill[y] / tot : 0.5;
      }
    }
    for (let i = 0; i < n; i++) {
      if (grid[i] !== UNKNOWN) continue;
      rowMsg[i] = 0.5 * rowMsg[i] + 0.5 * newRow[i];
      colMsg[i] = 0.5 * colMsg[i] + 0.5 * newCol[i];
      const rm = rowMsg[i];
      const cm = colMsg[i];
      const num = rm * cm;
      const den = num + (1 - rm) * (1 - cm);
      belief[i] = den > 0 ? num / den : 0.5;
    }
    if (work.used > work.limit) return null;
  }
  let bestCell = -1;
  let bestConf = -1;
  let bestP = 0.5;
  for (let i = 0; i < n; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const conf = Math.max(belief[i], 1 - belief[i]);
    if (conf > bestConf) {
      bestConf = conf;
      bestCell = i;
      bestP = belief[i];
    }
  }
  return { p: belief, bestCell, bestP, bestConf, rowMsg, colMsg };
}

// --- search ---------------------------------------------------------------

function dfs(puz, grid, depth, dR, dC) {
  if (depth > 400 || work.used > work.limit) return null;
  let st = propagate(puz, grid, dR, dC);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  // Full probing at the top of the tree, where it pays: it settles the
  // medium puzzles outright. Too dear on the big ones, so skip it there.
  if (depth <= 1) {
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (unknowns <= 2500) {
      const pr = probe(puz, grid, 150000);
      if (pr === 'solved') return grid;
      if (pr === 'contradiction' || pr === 'budget') return null;
      st = propagate(puz, grid, null, null);
      if (st === 'solved') return grid;
      if (st !== 'stuck') return null;
    }
  }
  // Belief-guided decision: a batch of the most confident cells, tried as
  // one move, with a second move that flips the batch's least confident
  // cell (the likeliest single mistake). A batch that contradicts on
  // arrival is repaired by leaving its least confident cells unfixed.
  // Every fix here is a branch: a wrong batch unwinds through the moves
  // above it, unlike a bare decimation that poisons the whole subtree.
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
  const m = unknowns > 500 ? bpBeliefs(puz, grid, 6) : marginals(puz, grid);
  if (!m) return null; // contradiction, or the budget ran out
  const cells = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const conf = Math.max(m.p[i], 1 - m.p[i]);
    if (conf >= 0.99) cells.push([conf, i, m.p[i] >= 0.5 ? FILLED : EMPTY]);
  }
  cells.sort((a, b) => b[0] - a[0]);
  if (cells.length > 0) {
    const batch = cells.slice(0, Math.min(20, cells.length));
    for (let variant = 0; variant < 2; variant++) {
      if (work.used > work.limit) return null;
      // The variant's move: the batch, optionally with its least
      // confident cell flipped.
      const move = batch.map(([c, i, v]) => [c, i, v]);
      if (variant === 1) {
        const last = move[move.length - 1];
        last[2] = last[2] === FILLED ? EMPTY : FILLED;
      }
      // Repair: leave the least confident cells of the move unfixed,
      // fewest first, until the move propagates cleanly.
      let child = null;
      for (let r = 0; r <= 3; r++) {
        if (work.used > work.limit) return null;
        const g = grid.slice();
        for (let t = 0; t < move.length - r; t++) g[move[t][1]] = move[t][2];
        const st2 = propagate(puz, g, null, null);
        if (st2 === 'solved') return g;
        if (st2 === 'stuck') {
          child = g;
          break;
        }
        if (st2 === 'budget') return null;
        // contradiction: drop one more of the least confident cells
      }
      if (!child) continue;
      const res = dfs(puz, child, depth + 1, null, null);
      if (res) return res;
      if (work.used > work.limit) return null;
    }
    return null;
  }
  // Nothing confident enough: branch on the single most confident cell.
  const cell = m.bestCell;
  if (cell < 0) return null;
  const { width: W, height: H } = puz;
  const first = m.bestP >= 0.5 ? FILLED : EMPTY;
  for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
    if (work.used > work.limit) return null;
    const g = grid.slice();
    g[cell] = v;
    const dR2 = new Uint8Array(H);
    const dC2 = new Uint8Array(W);
    dR2[(cell / W) | 0] = 1;
    dC2[cell % W] = 1;
    const r = dfs(puz, g, depth + 1, dR2, dC2);
    if (r) return r;
    if (work.used > work.limit) return null;
  }
  return null;
}

// Per-puzzle work cap by area: small puzzles are cheap, big ones get more.
function puzzleCap(puz) {
  const area = puz.width * puz.height;
  return Math.min(90000 + area * 130, 700000);
}

function solvePuzzle(puz) {
  const grid = new Int8Array(puz.width * puz.height);
  const savedLimit = work.limit;
  work.limit = Math.min(savedLimit, work.used + puzzleCap(puz));
  const solved = dfs(puz, grid, 0, null, null);
  work.limit = savedLimit;
  if (solved) return solved;
  // Fallback: a well-formed grid (empty cells) keeps the instance answered.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function render(puz, grid) {
  const { width: W, height: H } = puz;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// --- main -----------------------------------------------------------------

const ids = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];
// Cheapest first: bank the easy wins, spend the remaining budget on the big ones.
const jobs = [];
for (const id of ids) {
  const path = join(INPUT_DIR, id, 'puzzle.txt');
  if (!existsSync(path)) continue;
  const puz = parsePuzzle(readFileSync(path, 'utf8'));
  jobs.push({ id, puz });
}
jobs.sort((a, b) => a.puz.width * a.puz.height - b.puz.width * b.puz.height);

for (const { id, puz } of jobs) {
  const grid = solvePuzzle(puz);
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'solution.txt'), render(puz, grid), 'utf8');
}
