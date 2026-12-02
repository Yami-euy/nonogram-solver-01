// Nonogram solver, written from scratch for nonogram-solver-01-run-20261202.
//
// Approach:
//  1. Exact line solving: for each row/column, a forward/backward DP over the
//     clue's blocks finds every cell value shared by all consistent placements.
//     Propagate to a fixed point over dirty rows/columns.
//  2. Search: branch on the line (row or column) with the fewest unknown cells,
//     trying each of its consistent placements in turn (fewest placements
//     first); a single-cell branch is the fallback when a line has too many
//     placements to enumerate. Depth-first, deterministic order throughout.
//  3. All budgets are counted in work (line solves / search nodes), never in
//     wall-clock time, so two runs produce byte-identical output.
//
// Node 22, stdlib only. Reads puzzles from MAKEFUN_INPUT_DIR, writes
// /output/<id>/solution.txt under MAKEFUN_OUTPUT_DIR. Never touches the output
// directory itself (only per-puzzle subdirectories).

import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solver: exact DP over one line.
// ---------------------------------------------------------------------------

class LineSolver {
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyPref: Int32Array;
  filledPref: Int32Array;
  canEmpty: Uint8Array;
  diff: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    const stride = maxLen + 1;
    this.fwd = new Uint8Array((maxBlocks + 1) * stride);
    this.bwd = new Uint8Array((maxBlocks + 1) * stride);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.diff = new Int32Array(maxLen + 1);
  }

  // Deduce the line's cells from `clue`, writing the forced values into `out`
  // (UNKNOWN where not forced). Returns false on contradiction.
  // `line` holds the current known values; `out` is scratch of length L.
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const stride = L + 1;
    const { fwd, bwd, emptyPref, filledPref, canEmpty, diff } = this;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledPref[b] - filledPref[a] === 0;

    // fwd[j][i]: first j blocks fit inside cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * stride;
      const prev = (j - 1) * stride;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * stride + L] !== 1) return false;

    // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * stride + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * stride;
      const next = (j + 1) * stride;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * stride + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    // A cell may be empty iff some split point keeps both sides feasible.
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * stride + c] === 1 && bwd[j * stride + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    // A cell may be filled iff some block placement covers it. Mark covered
    // ranges with a difference array.
    for (let c = 0; c <= L; c++) diff[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const leftBase = j * stride;
      const rightBase = (j + 1) * stride;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[leftBase + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * stride + e] === 1
            : e < L && line[e] !== FILLED && bwd[rightBase + e + 1] === 1;
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      // A cell already known keeps its value: the DP tables above do not
      // look at the cell itself when testing "may be empty", so a FILLED
      // cell could otherwise be reset to UNKNOWN and propagation would
      // never reach a fixed point.
      if (line[c] === FILLED) {
        if (!f) return false;
        out[c] = FILLED;
      } else if (line[c] === EMPTY) {
        if (!e) return false;
        out[c] = EMPTY;
      } else {
        if (!f && !e) return false;
        out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
      }
    }
    return true;
  }
}

// Enumerate every full-line placement consistent with `line` and `clue`,
// up to `cap` placements. Returns the placements (each an Int8Array of
// FILLED/EMPTY values) and whether the count hit the cap.
function enumeratePlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
): { placements: Int8Array[]; capped: boolean } {
  const L = line.length;
  const k = clue.length;
  const placements: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  let capped = false;
  // Cells before the next block must hold no FILLED cell.
  const noFilled = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (line[i] === FILLED) return false;
    return true;
  };
  const place = (j: number, pos: number): void => {
    if (capped) return;
    if (j === k) {
      if (!noFilled(pos, L)) return;
      placements.push(cur.slice());
      if (placements.length >= cap) capped = true;
      return;
    }
    const len = clue[j]!;
    for (let s = pos; s + len <= L; s++) {
      if (capped) return;
      // Gap [pos, s) must be empty in the placement: no FILLED there, and
      // the separator cell before a non-first block must not be FILLED.
      if (!noFilled(pos, s)) break;
      if (j > 0 && line[s - 1] === FILLED) continue;
      let bad = false;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      place(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (capped) return;
    }
  };
  place(0, 0);
  return { placements, capped };
}

// ---------------------------------------------------------------------------
// Puzzle.
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Solver for one puzzle.
// ---------------------------------------------------------------------------

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  puzzle: Puzzle;
  ls: LineSolver;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  work: number;
  budget: number;
  nodes: number;
  best: Int8Array | null;
  bestUnknown: number;
  solution: Int8Array | null;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    const maxLen = Math.max(puzzle.width, puzzle.height);
    let maxBlocks = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(maxLen, Math.max(maxBlocks, 1));
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    this.work = 0;
    this.budget = budget;
    this.nodes = 0;
    this.best = null;
    this.bestUnknown = Infinity;
    this.solution = null;
  }

  // Line-solve one row; returns -1 on contradiction, else #cells changed.
  solveRow(grid: Int8Array, y: number, colDirty: Uint8Array, changedList: number[] | null): number {
    const { width: W } = this.puzzle;
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      this.rowBuf[x] = grid[y * W + x];
      if (this.rowBuf[x] === UNKNOWN) unknown++;
    }
    if (unknown === 0) return 0;
    if (++this.work > this.budget) return 0; // budget handled by caller
    if (!this.ls.solve(this.rowBuf, this.puzzle.rows[y]!, this.rowOut)) return -1;
    let changed = 0;
    for (let x = 0; x < W; x++) {
      if (this.rowOut[x] !== this.rowBuf[x]) {
        grid[y * W + x] = this.rowOut[x];
        colDirty[x] = 1;
        changed++;
        if (changedList) changedList.push(y * W + x);
      }
    }
    return changed;
  }

  solveCol(grid: Int8Array, x: number, rowDirty: Uint8Array, changedList: number[] | null): number {
    const { width: W, height: H } = this.puzzle;
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      this.colBuf[y] = grid[y * W + x];
      if (this.colBuf[y] === UNKNOWN) unknown++;
    }
    if (unknown === 0) return 0;
    if (++this.work > this.budget) return 0;
    if (!this.ls.solve(this.colBuf, this.puzzle.cols[x]!, this.colOut)) return -1;
    let changed = 0;
    for (let y = 0; y < H; y++) {
      if (this.colOut[y] !== this.colBuf[y]) {
        grid[y * W + x] = this.colOut[y];
        rowDirty[y] = 1;
        changed++;
        if (changedList) changedList.push(y * W + x);
      }
    }
    return changed;
  }

  // Propagate to a fixed point, starting from the given dirty lines (the
  // caller seeds exactly the lines that may have new information; at the
  // root that is every line). The grid must already be a fixed point
  // outside the dirty lines.
  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
    changedList: number[] | null = null,
  ): Status {
    const { width: W, height: H } = this.puzzle;
    for (;;) {
      let changed = 0;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        if (this.work >= this.budget) return 'budget';
        const c = this.solveRow(grid, y, colDirty, changedList);
        if (c < 0) return 'contradiction';
        changed += c;
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        if (this.work >= this.budget) return 'budget';
        const c = this.solveCol(grid, x, rowDirty, changedList);
        if (c < 0) return 'contradiction';
        changed += c;
      }
      if (changed === 0) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.puzzle, grid) ? 'solved' : 'contradiction';
  }

  allDirty(): { rowDirty: Uint8Array; colDirty: Uint8Array } {
    return {
      rowDirty: new Uint8Array(this.puzzle.height).fill(1),
      colDirty: new Uint8Array(this.puzzle.width).fill(1),
    };
  }

  // One trial: `grid` copied, `cell` set to `value`, propagated from just
  // that cell's row and column. A budget overrun reads as 'stuck' (the
  // trial proves nothing). Returns the trial grid and its status.
  trial(
    grid: Int8Array,
    cell: number,
    value: number,
  ): { grid: Int8Array; status: Status; changed: number[] } {
    const { width: W, height: H } = this.puzzle;
    const g = grid.slice();
    g[cell] = value;
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    rowDirty[(cell / W) | 0] = 1;
    colDirty[cell % W] = 1;
    const changed: number[] = [];
    const status = this.propagate(g, rowDirty, colDirty, changed);
    return { grid: g, status: status === 'budget' ? 'stuck' : status, changed };
  }

  // Probing on `grid` (changed in place): every unknown cell is tried both
  // ways. A value that contradicts is ruled out; the cells both trials
  // agree on are kept. Passes repeat until one moves nothing.
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.puzzle;
    for (let pass = 0; pass < 100; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= this.budget) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else if (a.changed.length > 0 && b.changed.length > 0) {
          // Cells both trials settled the same way are forced. Only cells
          // changed in trial `a` can qualify (agreement needs a value in
          // both trials), so scan that short list, not the whole grid.
          const changedRows = new Uint8Array(H);
          const changedCols = new Uint8Array(W);
          let changed = 0;
          for (const i of a.changed) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changedRows[(i / W) | 0] = 1;
              changedCols[i % W] = 1;
              changed++;
            }
          }
          if (changed > 0) {
            moved = true;
            const r = this.propagate(grid, changedRows, changedCols);
            if (r !== 'stuck') return r;
          }
        }
        if (this.work >= this.budget) return 'budget';
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.puzzle, grid) ? 'solved' : 'contradiction';
  }

  // The line with the fewest unknown cells (rows first on ties, then index),
  // and its placements when enumerable within the cap.
  chooseBranch(grid: Int8Array): {
    isRow: boolean;
    index: number;
    placements: Int8Array[] | null;
    cell: number;
  } | null {
    const { width: W, height: H } = this.puzzle;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = true;
        bestIndex = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIndex = x;
      }
    }
    if (bestIndex < 0) return null;
    // First unknown cell of the chosen line (cell-branch fallback).
    let cell = -1;
    if (bestIsRow) {
      for (let x = 0; x < W; x++) {
        if (grid[bestIndex * W + x] === UNKNOWN) {
          cell = bestIndex * W + x;
          break;
        }
      }
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[bestIndex * W + x];
      const { placements, capped } = enumeratePlacements(
        this.rowBuf,
        this.puzzle.rows[bestIndex]!,
        64,
      );
      return {
        isRow: true,
        index: bestIndex,
        placements: capped ? null : placements,
        cell,
      };
    }
    for (let y = 0; y < H; y++) {
      if (grid[y * W + bestIndex] === UNKNOWN) {
        cell = y * W + bestIndex;
        break;
      }
    }
    for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + bestIndex];
    const { placements, capped } = enumeratePlacements(
      this.colBuf,
      this.puzzle.cols[bestIndex]!,
      64,
    );
    return { isRow: false, index: bestIndex, placements: capped ? null : placements, cell };
  }

  dfs(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): boolean {
    if (this.solution) return true;
    if (++this.nodes > 200000) return false;
    if (this.work >= this.budget) return false;
    let status = this.propagate(grid, rowDirty, colDirty);
    if (status === 'solved') {
      this.solution = grid.slice();
      return true;
    }
    if (status === 'stuck') {
      status = this.probe(grid);
      if (status === 'solved') {
        this.solution = grid.slice();
        return true;
      }
    }
    if (status !== 'stuck') return false;
    const unknown = countUnknown(grid);
    if (unknown < this.bestUnknown) {
      this.bestUnknown = unknown;
      this.best = grid.slice();
    }
    const branch = this.chooseBranch(grid);
    if (!branch) return false;
    const { width: W, height: H } = this.puzzle;
    if (branch.placements && branch.placements.length > 1) {
      for (const p of branch.placements) {
        const g = grid.slice();
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        if (branch.isRow) {
          rd[branch.index] = 1;
          for (let x = 0; x < W; x++) {
            if (g[branch.index * W + x] !== p[x]) cd[x] = 1;
            g[branch.index * W + x] = p[x]!;
          }
        } else {
          cd[branch.index] = 1;
          for (let y = 0; y < H; y++) {
            if (g[y * W + branch.index] !== p[y]) rd[y] = 1;
            g[y * W + branch.index] = p[y]!;
          }
        }
        if (this.dfs(g, rd, cd)) return true;
        if (this.solution || this.work >= this.budget || this.nodes > 200000) return false;
      }
      return false;
    }
    // Fallback: branch on one cell, filled first.
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[branch.cell] = v;
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      rd[(branch.cell / W) | 0] = 1;
      cd[branch.cell % W] = 1;
      if (this.dfs(g, rd, cd)) return true;
      if (this.solution || this.work >= this.budget || this.nodes > 200000) return false;
    }
    return false;
  }

  run(): Int8Array {
    const grid = new Int8Array(this.puzzle.width * this.puzzle.height);
    const { rowDirty, colDirty } = this.allDirty();
    this.dfs(grid, rowDirty, colDirty);
    if (this.solution) return this.solution;
    // Best partial grid seen (fewest unknowns); unknowns become '.'.
    return this.best ?? grid;
  }
}

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid, y * W, 1, W), puzzle.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!sameClue(lineClue(grid, x, W, H), puzzle.cols[x]!)) return false;
  }
  return true;
}

function lineClue(grid: Int8Array, start: number, step: number, n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function gridToText(grid: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Work budget per puzzle, counted in line solves: scales with puzzle size
// so big puzzles get the search room they need while the whole set stays
// far inside the 60 s wall on any machine.
//
// Calibrated on the practice set: the 40-50 tier needed up to ~73k solves
// to finish (probing does the heavy lifting there), while the 60-70 tier
// never comes close even at 10x budget (best grid still ~3,300 cells
// unknown), so capping it low only saves wall time. Small puzzles finish
// in a few hundred solves; the cap never binds them.
function budgetFor(cells: number): number {
  return cells <= 2500 ? 120000 : 70000;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const solver = new Solver(puzzle, budgetFor(puzzle.width * puzzle.height));
    const grid = solver.run();
    // Only ever create per-puzzle subdirectories below the output dir, and
    // never remove, move or chmod the output dir itself. Modes are set
    // explicitly (writeFileSync's mode is masked by the umask, so a plain
    // write could land at 0640 under a strict umask).
    const outDir = join(O, id);
    mkdirSync(outDir, { recursive: true });
    chmodSync(outDir, 0o755);
    const outFile = join(outDir, 'solution.txt');
    writeFileSync(outFile, gridToText(grid, puzzle.width, puzzle.height), {
      mode: 0o644,
    });
    chmodSync(outFile, 0o644);
  }
}

main();
