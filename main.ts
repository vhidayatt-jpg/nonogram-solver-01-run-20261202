// Nonogram solver: exact line DP + fixpoint propagation + budgeted full probing +
// loopy belief propagation + BP-guided depth-first search. Deterministic: no
// clock, no Math.random, no environment reads. Every run emits 10 format-valid
// solution.txt files.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2; // unknown / filled / empty

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// ---------- exact line solver (forward/backward DP over block placements) ----------
class LineSolver {
  constructor(maxL, maxK) {
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canE = new Uint8Array(maxL);
    this.mark = new Int32Array(maxL + 1);
    this.preE = new Int32Array(maxL + 1);
    this.preF = new Int32Array(maxL + 1);
  }
  solve(line, clue, out) {
    const L = line.length, k = clue.length;
    const { fwd, bwd, canE, mark, preE, preF } = this;
    const W1 = L + 1, W2 = L + 2;
    // Scratch buffers are reused across calls: cells never written in a call
    // (fwd[j][0], bwd[j][L]) must read as 0, so clear them up front.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
      preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    }
    const noE = (a, b) => preE[b] - preE[a] === 0;
    const noF = (a, b) => preF[b] - preF[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
        const s = i - len;
        if (!ok && s >= 0 && noE(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== F && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noE(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    canE.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === F) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
      }
    }
    mark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        mark[s]++; mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const canF = run > 0, ce = canE[c] === 1;
      if (!canF && !ce) return false;
      out[c] = canF && ce ? U : canF ? F : E;
    }
    return true;
  }
}

// ---------- per-puzzle solver ----------
class Solver {
  constructor(p) {
    this.p = p;
    this.w = p.w; this.h = p.h;
    const maxL = Math.max(p.w, p.h);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.ls = new LineSolver(maxL, maxK);
    this.rowBuf = new Int8Array(p.w);
    this.rowOut = new Int8Array(p.w);
    this.colBuf = new Int8Array(p.h);
    this.colOut = new Int8Array(p.h);
    this.work = 0;
    this.budget = 0;
    this.nodes = 0;
    this.nodeBudget = 0;
  }
  outOfBudget() { return this.work > this.budget || this.nodes > this.nodeBudget; }

  propagate(g, dr, dc) {
    const { w, h, p, ls } = this;
    const rowDirty = dr ?? new Uint8Array(h).fill(1);
    const colDirty = dc ?? new Uint8Array(w).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < h; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < w; x++) { this.rowBuf[x] = g[y * w + x]; if (g[y * w + x] === U) unk++; }
        if (unk === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!ls.solve(this.rowBuf, p.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < w; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) { g[y * w + x] = this.rowOut[x]; colDirty[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < w; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < h; y++) { this.colBuf[y] = g[y * w + x]; if (g[y * w + x] === U) unk++; }
        if (unk === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!ls.solve(this.colBuf, p.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < h; y++) {
          if (this.colOut[y] !== this.colBuf[y]) { g[y * w + x] = this.colOut[y]; rowDirty[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
    return this.verify(g) ? 'solved' : 'contradiction';
  }

  verify(g) {
    const { w, h, p } = this;
    const clueOf = (cells) => {
      const out = []; let run = 0;
      for (const c of cells) {
        if (c === F) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < h; y++) if (!same(clueOf(g.subarray(y * w, (y + 1) * w)), p.rows[y])) return false;
    for (let x = 0; x < w; x++) {
      const col = new Array(h);
      for (let y = 0; y < h; y++) col[y] = g[y * w + x];
      if (!same(clueOf(col), p.cols[x])) return false;
    }
    return true;
  }

  trial(g, cell, value, cap) {
    const { w, h } = this;
    const g2 = g.slice();
    g2[cell] = value;
    const dr = new Uint8Array(h), dc = new Uint8Array(w);
    dr[(cell / w) | 0] = 1; dc[cell % w] = 1;
    const save = this.budget;
    this.budget = Math.min(save, this.work + cap);
    const st = this.propagate(g2, dr, dc);
    this.budget = save;
    return { grid: g2, status: st };
  }

  // Full probing with deterministic caps: per-trial work cap + total probe work cap.
  probe(g, trialCap, probeCap) {
    let st = this.propagate(g, null, null);
    if (st !== 'stuck') return st;
    const N = g.length;
    const probeStart = this.work;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < N; cell++) {
        if (g[cell] !== U) continue;
        if (this.work - probeStart > probeCap || this.outOfBudget()) return 'budget';
        const a = this.trial(g, cell, F, trialCap);
        if (a.status === 'solved') { g.set(a.grid); return 'solved'; }
        const b = this.trial(g, cell, E, trialCap);
        if (b.status === 'solved' && a.status === 'contradiction') { g.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { g.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { g.set(a.grid); changed = true; }
        else if (a.status !== 'budget' && b.status !== 'budget') {
          for (let i = 0; i < N; i++) {
            if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            st = this.propagate(g, null, null);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  solve() {
    const N = this.w * this.h;
    const start = new Int8Array(N);
    // Root: propagate to fixpoint + budgeted full probing. Probing is worth its
    // cost here: it collapses the search tree on the big puzzles (i008 needs
    // ~1k DFS nodes with it, ~80k without).
    let st = this.probe(start, 300, 30000);
    if (st === 'solved') return start;
    if (st === 'contradiction') return null;
    // Belief-propagation marginals from the probed grid: static branch ordering.
    const beliefs = this.bp(start, 12);
    let solution = null;
    const visit = (g, changedCell) => {
      if (solution || this.outOfBudget()) return;
      if (++this.nodes > this.nodeBudget) return;
      // Only the changed cell's row/column are dirty: the parent was already
      // at a fixpoint, so propagation restarts from those two lines.
      let s;
      if (changedCell < 0) {
        s = this.propagate(g, null, null);
      } else {
        const dr = new Uint8Array(this.h), dc = new Uint8Array(this.w);
        dr[(changedCell / this.w) | 0] = 1;
        dc[changedCell % this.w] = 1;
        s = this.propagate(g, dr, dc);
      }
      if (s === 'solved') { solution = g; return; }
      if (s !== 'stuck') return;
      // Branch on the most BP-biased unknown cell, trying its likelier value first.
      const cell = this.bpBranchCell(g, beliefs);
      if (cell < 0) return;
      const order = beliefs[cell] >= 0.5 ? [F, E] : [E, F];
      for (const v of order) {
        const g2 = g.slice();
        g2[cell] = v;
        visit(g2, cell);
        if (solution || this.outOfBudget()) return;
      }
    };
    visit(start, -1);
    return solution;
  }

  // Unknown cell with the most extreme BP belief (closest to 0 or 1).
  bpBranchCell(g, beliefs) {
    let best = -1, bestScore = -1;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) continue;
      const s = Math.abs(beliefs[i] - 0.5);
      if (s > bestScore) { bestScore = s; best = i; }
    }
    return best;
  }

  // Loopy belief propagation on the row/column factor graph, from the current
  // partial grid. Returns per-cell P(filled) for unknown cells (fixed cells
  // keep 0/1). Line marginals come from a weighted forward/backward DP over
  // block placements, with cavity weights from the other direction's messages.
  bp(g, rounds) {
    const { w, h, p } = this;
    const N = w * h;
    const b = new Float64Array(N);
    for (let i = 0; i < N; i++) b[i] = g[i] === F ? 1 : g[i] === E ? 0 : 0.5;
    const msgR = new Float64Array(N).fill(0.5);
    const msgC = new Float64Array(N).fill(0.5);
    const maxL = Math.max(w, h);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    // Weighted line DP scratch: fwd/bwd are (maxK+1) x (maxL+1) log-free weights.
    const fwd = new Float64Array((maxK + 1) * (maxL + 1));
    const bwd = new Float64Array((maxK + 1) * (maxL + 1));
    const wF = new Float64Array(maxL);
    const wE = new Float64Array(maxL);
    const diff = new Float64Array(maxL + 1);
    const clamp = (v) => (v < 0.001 ? 0.001 : v > 0.999 ? 0.999 : v);
    // One line's factor-to-cell messages. `fixed` holds the line's cell states
    // (U/F/E); `cav` the cavity P(filled) from the other direction. Writes
    // P(filled) messages into `out` for unknown cells.
    const lineMsg = (fixed, clue, cav, out) => {
      const L = fixed.length, k = clue.length;
      const W = L + 1;
      for (let i = 0; i < L; i++) {
        if (fixed[i] === F) { wF[i] = 1; wE[i] = 0; }
        else if (fixed[i] === E) { wF[i] = 0; wE[i] = 1; }
        else { wF[i] = clamp(cav[i]); wE[i] = 1 - wF[i]; }
      }
      fwd.fill(0);
      bwd.fill(0);
      fwd[0] = 1;
      for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * wE[i - 1];
      for (let j = 1; j <= k; j++) {
        const len = clue[j - 1];
        const base = j * W, prev = (j - 1) * W;
        for (let i = 1; i <= L; i++) {
          let v = fwd[base + i - 1] * wE[i - 1];
          const s = i - len;
          if (s >= 0) {
            let prod = 1;
            for (let t = s; t < i; t++) prod *= wF[t];
            const before = s === 0 ? (j === 1 ? 1 : 0) : fwd[prev + s - 1] * wE[s - 1];
            v += before * prod;
          }
          fwd[base + i] = v;
        }
      }
      const Z = fwd[k * W + L];
      if (!(Z > 0)) return false;
      for (let i = 0; i <= L; i++) {
        let v = 1;
        for (let t = i; t < L; t++) v *= wE[t];
        bwd[k * W + i] = v;
      }
      for (let j = k - 1; j >= 0; j--) {
        const len = clue[j];
        const base = j * W, next = (j + 1) * W;
        for (let i = L - 1; i >= 0; i--) {
          let v = wE[i] * bwd[base + i + 1];
          const e = i + len;
          if (e <= L) {
            let prod = 1;
            for (let t = i; t < e; t++) prod *= wF[t];
            const after = j === k - 1 ? bwd[k * W + e] : e < L ? wE[e] * bwd[next + e + 1] : 0;
            v += prod * after;
          }
          bwd[base + i] = v;
        }
      }
      // filledWeight per cell via range-add difference array over placements.
      diff.fill(0, 0, L + 1);
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        for (let s = 0; s + len <= L; s++) {
          const e = s + len;
          let prod = 1;
          for (let t = s; t < e; t++) prod *= wF[t];
          if (prod === 0) continue;
          const before = s === 0 ? (j === 0 ? 1 : 0) : fwd[j * W + s - 1] * wE[s - 1];
          if (before === 0) continue;
          const after = j === k - 1 ? bwd[k * W + e] : e < L ? wE[e] * bwd[(j + 1) * W + e + 1] : 0;
          const val = before * prod * after;
          if (val === 0) continue;
          diff[s] += val;
          diff[e] -= val;
        }
      }
      let run = 0;
      for (let c = 0; c < L; c++) {
        run += diff[c];
        if (fixed[c] !== U) continue;
        const filledW = run; // includes wF[c]
        let emptyW = 0;
        for (let j = 0; j <= k; j++) emptyW += fwd[j * W + c] * bwd[j * W + c + 1];
        emptyW *= wE[c]; // includes wE[c]
        // Divide out the cell's own cavity weight to get the factor message.
        const mF = (filledW / wF[c]) / (filledW / wF[c] + emptyW / wE[c]);
        out[c] = clamp(mF);
      }
      return true;
    };
    const rowFixed = new Int8Array(w);
    const rowCav = new Float64Array(w);
    const rowOut = new Float64Array(w);
    const colFixed = new Int8Array(h);
    const colCav = new Float64Array(h);
    const colOut = new Float64Array(h);
    for (let r = 0; r < rounds; r++) {
      let maxChange = 0;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) { rowFixed[x] = g[y * w + x]; rowCav[x] = msgC[y * w + x]; }
        if (!lineMsg(rowFixed, p.rows[y], rowCav, rowOut)) continue;
        for (let x = 0; x < w; x++) {
          if (g[y * w + x] !== U) continue;
          const d = Math.abs(rowOut[x] - msgR[y * w + x]);
          if (d > maxChange) maxChange = d;
          msgR[y * w + x] = rowOut[x];
        }
      }
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) { colFixed[y] = g[y * w + x]; colCav[y] = msgR[y * w + x]; }
        if (!lineMsg(colFixed, p.cols[x], colCav, colOut)) continue;
        for (let y = 0; y < h; y++) {
          if (g[y * w + x] !== U) continue;
          const d = Math.abs(colOut[y] - msgC[y * w + x]);
          if (d > maxChange) maxChange = d;
          msgC[y * w + x] = colOut[y];
        }
      }
      for (let i = 0; i < N; i++) {
        if (g[i] !== U) continue;
        const nb = (msgR[i] * msgC[i]) / (msgR[i] * msgC[i] + (1 - msgR[i]) * (1 - msgC[i]));
        const upd = 0.5 * b[i] + 0.5 * nb;
        const d = Math.abs(upd - b[i]);
        if (d > maxChange) maxChange = d;
        b[i] = upd;
      }
      if (maxChange < 0.002) break;
    }
    return b;
  }
}

// ---------- driver ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
for (const id of ids) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const s = new Solver(p);
  const cells = p.w * p.h;
  s.budget = 400000;
  s.nodeBudget = 2500;
  let grid = s.solve();
  if (!grid) {
    grid = new Int8Array(cells);
    s.work = 0; s.budget = 100000;
    s.propagate(grid, null, null);
  }
  const lines = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === F ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
