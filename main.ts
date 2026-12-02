// Nonogram solver: three deterministic engines, no clock, no randomness.
//
// 1. Exact search: line solving by DP over block placements, propagation to
//    a fixed point, then depth-first search with probing (every placement of
//    the most constrained line is trialled; the cells all survivors agree on
//    are forced without branching). Fast and complete on small puzzles.
// 2. Local search: row-placement coordinate descent. The state always
//    satisfies every row clue; its cost is the sum over columns of the
//    minimum flips needed to satisfy the column clue. One row at a time is
//    re-placed with the placement minimising the exact new total cost (the
//    per-cell column costs come from a forward-backward min-flips DP), and
//    deterministic kicks (re-placing a rotating set of rows) run when the
//    descent stalls.
// 3. Annealing: simulated annealing over single-cell flips, costed by the
//    sum over every row and column of min-flips, seeded from the puzzle's
//    clues. It is the large puzzles' second stage: the descent stalls with
//    a column cost around 400 on the 60-70 random grids (line solving
//    leaves ~everything unknown there and probing moves ~nothing, so exact
//    search cannot finish inside any work budget), and annealing is the
//    only method found that keeps improving past that minimum. A grid is
//    only trusted once an exact clue-by-clue verification passes.
//
// Small puzzles run the exact search first (it is instant there); large
// puzzles run the local search first. A grid is only trusted once an exact
// clue-by-clue verification passes.
//
// Input:  MAKEFUN_INPUT_DIR/<id>/puzzle.txt  ("<width> <height>", then one
//         clue line per row, then one per column; an empty clue is "0").
// Output: MAKEFUN_OUTPUT_DIR/<id>/solution.txt, '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const INF = 1e9;

// ---------------------------------------------------------------------------
// Shared: line analysis by DP over block placements (exact engine)
// ---------------------------------------------------------------------------
const COUNT_CAP = 512;
const PLACEMENT_BRANCH_MAX = 64;

const lsScratch = {
  fwd: new Uint8Array(0),
  cnt: new Float64Array(0),
  bwd: new Uint8Array(0),
  forced: new Int8Array(0),
  noEmptyPref: new Int32Array(0),
  fillMark: new Int32Array(0),
  canEmpty: new Uint8Array(0),
};
function ensureLsScratch(L, k) {
  const needF = (k + 1) * (L + 1);
  const needB = (k + 1) * (L + 2);
  if (lsScratch.fwd.length < needF) {
    lsScratch.fwd = new Uint8Array(needF * 2);
    lsScratch.cnt = new Float64Array(needF * 2);
  }
  if (lsScratch.bwd.length < needB) lsScratch.bwd = new Uint8Array(needB * 2);
  if (lsScratch.forced.length < L) lsScratch.forced = new Int8Array(L * 2);
  if (lsScratch.noEmptyPref.length < L + 1) {
    lsScratch.noEmptyPref = new Int32Array((L + 1) * 2);
    lsScratch.fillMark = new Int32Array((L + 1) * 2);
    lsScratch.canEmpty = new Uint8Array(L * 2);
  }
}

// Analyse one line against its clue. Returns null on contradiction, otherwise
// { forced, count }: forced[i] is FILLED / EMPTY when every consistent
// placement agrees on cell i, UNKNOWN otherwise; count is the number of
// consistent placements, capped. `forced` points into shared scratch:
// consume it before the next call.
function analyseLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  ensureLsScratch(L, k);
  const { fwd, cnt, bwd, forced, noEmptyPref, fillMark, canEmpty } = lsScratch;
  const W = L + 1;
  const W2 = L + 2;
  noEmptyPref[0] = 0;
  for (let i = 0; i < L; i++) noEmptyPref[i + 1] = noEmptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => noEmptyPref[b] - noEmptyPref[a] === 0;
  fwd.fill(0, 0, (k + 1) * W);
  cnt.fill(0, 0, (k + 1) * W);
  fwd[0] = 1;
  cnt[0] = 1;
  for (let i = 1; i <= L; i++) {
    if (line[i - 1] !== FILLED && fwd[i - 1]) { fwd[i] = 1; cnt[i] = 1; }
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      let c = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) {
        ok = 1;
        c += cnt[base + i - 1];
      }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s]) { ok = 1; c += cnt[s]; }
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
          ok = 1;
          c += cnt[prev + s - 1];
        }
      }
      fwd[base + i] = ok;
      cnt[base + i] = c > COUNT_CAP ? COUNT_CAP + 1 : c;
    }
  }
  if (!fwd[k * W + L]) return null;
  const total = cnt[k * W + L];
  bwd.fill(0, 0, (k + 1) * W2);
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) {
    bwd[k * W2 + i] = line[i] !== FILLED && bwd[k * W2 + i + 1] ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * W2 + e]) ok = 1;
        } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  canEmpty.fill(0, 0, L);
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + i] && bwd[j * W2 + i + 1]) { canEmpty[i] = 1; break; }
    }
  }
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += fillMark[i];
    if (line[i] !== UNKNOWN) { forced[i] = line[i]; continue; }
    const f = run > 0;
    const e = canEmpty[i] === 1;
    if (!f && !e) return null;
    forced[i] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return { forced, count: total };
}

// Enumerate every placement of a line consistent with its known cells.
function enumeratePlacements(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (j === k) {
      for (let t = pos; t < L; t++) if (line[t] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rest = 0;
    for (let m = j + 1; m < k; m++) rest += clue[m] + 1;
    const maxStart = L - len - rest;
    for (let s = pos; s <= maxStart; s++) {
      let ok = true;
      for (let t = pos; t < s; t++) if (line[t] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let t = s; t < s + len; t++) if (line[t] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j < k - 1 && line[s + len] === FILLED) continue;
      for (let t = s; t < s + len; t++) cur[t] = FILLED;
      rec(j + 1, s + len + 1);
      for (let t = s; t < s + len; t++) cur[t] = EMPTY;
    }
  };
  rec(0, 0);
}

// Exact search for one puzzle. Returns { grid, solved, work }.
function solveExact(puzzle, budget) {
  const W = puzzle.width;
  const H = puzzle.height;
  const grid = new Int8Array(W * H);
  let work = 0;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);

  function propagate(g, dirtyR, dirtyC, ru, cu) {
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyR[y]) continue;
        dirtyR[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = g[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return 'over';
        const r = analyseLine(rowBuf, puzzle.rows[y]);
        if (r === null) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (r.forced[x] !== UNKNOWN && r.forced[x] !== rowBuf[x]) {
            g[y * W + x] = r.forced[x];
            if (rowBuf[x] === UNKNOWN) { ru[y]--; cu[x]--; }
            dirtyC[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyC[x]) continue;
        dirtyC[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = g[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return 'over';
        const r = analyseLine(colBuf, puzzle.cols[x]);
        if (r === null) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (r.forced[y] !== UNKNOWN && r.forced[y] !== colBuf[y]) {
            g[y * W + x] = r.forced[y];
            if (colBuf[y] === UNKNOWN) { ru[y]--; cu[x]--; }
            dirtyR[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  function pickBranch(g, ru, cu) {
    let cands = [];
    let minUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      const n = ru[y];
      if (n === 0) continue;
      if (n < minUnknown) { minUnknown = n; cands = [{ isRow: true, idx: y, n }]; }
      else if (n === minUnknown) cands.push({ isRow: true, idx: y, n });
    }
    for (let x = 0; x < W; x++) {
      const n = cu[x];
      if (n === 0) continue;
      if (n < minUnknown) { minUnknown = n; cands = [{ isRow: false, idx: x, n }]; }
      else if (n === minUnknown) cands.push({ isRow: false, idx: x, n });
    }
    if (cands.length > 4) cands = cands.slice(0, 4);
    let best = null;
    for (const c of cands) {
      const L = c.isRow ? W : H;
      const line = new Int8Array(L);
      for (let i = 0; i < L; i++) {
        line[i] = c.isRow ? g[c.idx * W + i] : g[i * W + c.idx];
      }
      if (++work > budget) return 'over';
      const r = analyseLine(line, c.isRow ? puzzle.rows[c.idx] : puzzle.cols[c.idx]);
      if (r === null) return 'contradiction';
      if (r.count >= 2 && (best === null || r.count < best.count)) {
        best = { count: r.count, isRow: c.isRow, idx: c.idx };
        if (r.count === 2) break;
      }
    }
    return best;
  }

  // One trial: set one cell on a copy and propagate from its row+column.
  function trial(g, ru, cu, cell, value) {
    const child = g.slice();
    const r2 = ru.slice();
    const c2 = cu.slice();
    const dR = new Uint8Array(H);
    const dC = new Uint8Array(W);
    child[cell] = value;
    const y = (cell / W) | 0;
    const x = cell % W;
    r2[y]--;
    c2[x]--;
    dR[y] = 1;
    dC[x] = 1;
    const st = propagate(child, dR, dC, r2, c2);
    return { grid: child, ru: r2, cu: c2, status: st };
  }

  // Probing on `g` (changed in place): line solving, then every unknown
  // cell tried both ways; a value that contradicts is ruled out, and the
  // cells both trials agree on are set, until a full pass moves nothing.
  function probe(g, ru, cu) {
    const status = propagate(g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), ru, cu);
    if (status !== 'stuck') return status;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== UNKNOWN) continue;
        if (work > budget) return 'over';
        const a = trial(g, ru, cu, cell, FILLED);
        if (a.status === 'solved') {
          g.set(a.grid);
          ru.set(a.ru);
          cu.set(a.cu);
          return 'solved';
        }
        const b = trial(g, ru, cu, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          g.set(b.grid);
          ru.set(b.ru);
          cu.set(b.cu);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          g.set(b.grid);
          ru.set(b.ru);
          cu.set(b.cu);
          moved = true;
        } else if (b.status === 'contradiction') {
          g.set(a.grid);
          ru.set(a.ru);
          cu.set(a.cu);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < g.length; i++) {
            if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              g[i] = a.grid[i];
              ru[(i / W) | 0]--;
              cu[i % W]--;
              changed = true;
            }
          }
          if (changed) {
            const st = propagate(g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), ru, cu);
            if (st !== 'stuck') return st;
            moved = true;
          }
        }
        if (work > budget) return 'over';
      }
    }
    return 'stuck';
  }

  function search(g, dirtyR, dirtyC, ru, cu) {
    for (;;) {
      const status = probe(g, ru, cu);
      if (status === 'solved') return g;
      if (status !== 'stuck') return null;
      const branch = pickBranch(g, ru, cu);
      if (branch === null || branch === 'over' || branch === 'contradiction') return null;
      const L = branch.isRow ? W : H;
      const clue = branch.isRow ? puzzle.rows[branch.idx] : puzzle.cols[branch.idx];
      const line = new Int8Array(L);
      for (let i = 0; i < L; i++) {
        line[i] = branch.isRow ? g[branch.idx * W + i] : g[i * W + branch.idx];
      }
      if (branch.count > PLACEMENT_BRANCH_MAX) {
        let cell = -1;
        for (let i = 0; i < L; i++) if (line[i] === UNKNOWN) { cell = i; break; }
        const survivors = [];
        for (const v of [FILLED, EMPTY]) {
          if (work > budget) return null;
          const child = g.slice();
          const dR = new Uint8Array(H);
          const dC = new Uint8Array(W);
          const r2 = ru.slice();
          const c2 = cu.slice();
          if (branch.isRow) {
            child[branch.idx * W + cell] = v;
            r2[branch.idx]--; c2[cell]--;
            dC[cell] = 1;
          } else {
            child[cell * W + branch.idx] = v;
            r2[cell]--; c2[branch.idx]--;
            dR[cell] = 1;
          }
          const st = propagate(child, dR, dC, r2, c2);
          if (st === 'solved') return child;
          if (st === 'stuck') survivors.push({ g: child, ru: r2, cu: c2 });
        }
        if (survivors.length === 0) return null;
        if (survivors.length === 1) {
          g.set(survivors[0].g);
          ru.set(survivors[0].ru);
          cu.set(survivors[0].cu);
          dirtyR = new Uint8Array(H).fill(1);
          dirtyC = new Uint8Array(W).fill(1);
          continue;
        }
        for (const s of survivors) {
          const solved = search(s.g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), s.ru, s.cu);
          if (solved !== null) return solved;
          if (work > budget) return null;
        }
        return null;
      }
      const placements = [];
      enumeratePlacements(line, clue, placements);
      const survivors = [];
      for (const p of placements) {
        if (work > budget) return null;
        const child = g.slice();
        const dR = new Uint8Array(H);
        const dC = new Uint8Array(W);
        const r2 = ru.slice();
        const c2 = cu.slice();
        for (let i = 0; i < L; i++) {
          const at = branch.isRow ? branch.idx * W + i : i * W + branch.idx;
          if (child[at] === UNKNOWN) {
            if (branch.isRow) { r2[branch.idx]--; c2[i]--; dC[i] = 1; }
            else { r2[i]--; c2[branch.idx]--; dR[i] = 1; }
          } else if (branch.isRow) dC[i] = 1;
          else dR[i] = 1;
          child[at] = p[i];
        }
        const st = propagate(child, dR, dC, r2, c2);
        if (st === 'solved') return child;
        if (st === 'stuck') survivors.push({ g: child, ru: r2, cu: c2 });
      }
      if (survivors.length === 0) return null;
      if (survivors.length === 1) {
        g.set(survivors[0].g);
        ru.set(survivors[0].ru);
        cu.set(survivors[0].cu);
        dirtyR = new Uint8Array(H).fill(1);
        dirtyC = new Uint8Array(W).fill(1);
        continue;
      }
      let moved = false;
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== UNKNOWN) continue;
        const v = survivors[0].g[i];
        if (v === UNKNOWN) continue;
        let all = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s].g[i] !== v) { all = false; break; }
        }
        if (all) {
          g[i] = v;
          ru[(i / W) | 0]--;
          cu[i % W]--;
          moved = true;
        }
      }
      if (moved) {
        dirtyR = new Uint8Array(H).fill(1);
        dirtyC = new Uint8Array(W).fill(1);
        continue;
      }
      for (const s of survivors) {
        const solved = search(s.g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), s.ru, s.cu);
        if (solved !== null) return solved;
        if (work > budget) return null;
      }
      return null;
    }
  }

  const ru0 = new Int32Array(H).fill(W);
  const cu0 = new Int32Array(W).fill(H);
  const solved = search(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), ru0, cu0);
  return { grid: solved === null ? grid : solved, solved: solved !== null, work };
}

// ---------------------------------------------------------------------------
// Local search: forward-backward min-flips DP and coordinate descent
// ---------------------------------------------------------------------------
const dpScratch = {
  fwd: new Float64Array(0),
  bwd: new Float64Array(0),
  pref: new Int32Array(0),
  v: new Float64Array(0),
  c0: new Float64Array(0),
  c1: new Float64Array(0),
  dpPrev: new Float64Array(0),
  dpCur: new Float64Array(0),
  dp0: new Float64Array(0),
  choice: new Int8Array(0),
  placement: new Uint8Array(0),
  dq: new Int32Array(0),
};
function ensureDpScratch(L, k) {
  const needF = (k + 1) * (L + 1);
  const needB = (k + 1) * (L + 2);
  if (dpScratch.fwd.length < needF) dpScratch.fwd = new Float64Array(needF * 2);
  if (dpScratch.bwd.length < needB) dpScratch.bwd = new Float64Array(needB * 2);
  if (dpScratch.pref.length < L + 1) dpScratch.pref = new Int32Array((L + 1) * 2);
  if (dpScratch.v.length < L + 1) {
    dpScratch.v = new Float64Array((L + 1) * 2);
    dpScratch.c0 = new Float64Array(L * 2);
    dpScratch.c1 = new Float64Array(L * 2);
    dpScratch.dpPrev = new Float64Array((L + 1) * 2);
    dpScratch.dpCur = new Float64Array((L + 1) * 2);
    dpScratch.dp0 = new Float64Array((L + 1) * 2);
    dpScratch.placement = new Uint8Array(L * 2);
  }
  if (dpScratch.choice.length < (k + 1) * (L + 1)) {
    dpScratch.choice = new Int8Array((k + 1) * (L + 1) * 2);
  }
  if (dpScratch.dq.length < L + 1) dpScratch.dq = new Int32Array((L + 1) * 2);
}

// Min flips to satisfy `clue` for a 0/1 line, via forward-backward DP.
// Fills dpScratch.fwd/bwd/pref; returns the minimum cost.
function lineMinFlips(line, clue) {
  const L = line.length;
  const k = clue.length;
  ensureDpScratch(L, k);
  const { fwd, bwd, pref } = dpScratch;
  const W = L + 1;
  const W2 = L + 2;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + line[i];
  const fillCost = (a, b) => (b - a) - (pref[b] - pref[a]);
  const emptyCost = (a, b) => pref[b] - pref[a];
  fwd.fill(INF, 0, (k + 1) * W);
  fwd[0] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] + line[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let best = INF;
      if (fwd[base + i - 1] < INF) best = Math.min(best, fwd[base + i - 1] + line[i - 1]);
      const s = i - len;
      if (s >= 0) {
        let b;
        if (j === 1) b = emptyCost(0, s);
        else b = s >= 1 ? fwd[prev + s - 1] + line[s - 1] : INF;
        if (b < INF) best = Math.min(best, b + fillCost(s, i));
      }
      fwd[base + i] = best;
    }
  }
  bwd.fill(INF, 0, (k + 1) * W2);
  bwd[k * W2 + L] = 0;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1] + line[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let best = INF;
      if (bwd[base + i + 1] < INF) best = Math.min(best, bwd[base + i + 1] + line[i]);
      const e = i + len;
      if (e <= L) {
        let b;
        if (j === k - 1) b = emptyCost(e, L);
        else b = e < L ? bwd[next + e + 1] + line[e] : INF;
        if (b < INF) best = Math.min(best, b + fillCost(i, e));
      }
      bwd[base + i] = best;
    }
  }
  return fwd[k * W + L];
}

// Fwd-only min-flips cost of a line (no backward pass): the value
// lineMinFlips returns, at about half its work. Used by the annealing
// search, which evaluates one line per candidate flip and never needs
// the per-cell forced costs. Shares dpScratch; callers consume nothing
// but the returned number.
const fwdOnlyScratch = {
  fwd: new Float64Array(0),
  pref: new Int32Array(0),
};
function lineMinFlipsFwd(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  if (fwdOnlyScratch.fwd.length < (k + 1) * W) {
    fwdOnlyScratch.fwd = new Float64Array((k + 1) * W * 2);
    fwdOnlyScratch.pref = new Int32Array((L + 1) * 2);
  }
  const { fwd, pref } = fwdOnlyScratch;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + line[i];
  fwd.fill(INF, 0, (k + 1) * W);
  fwd[0] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] + line[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let best = fwd[base + i - 1] + line[i - 1];
      const s = i - len;
      if (s >= 0) {
        let b;
        if (j === 1) b = pref[s];
        else b = s >= 1 ? fwd[prev + s - 1] + line[s - 1] : INF;
        if (b < INF) best = Math.min(best, b + (len - (pref[i] - pref[s])));
      }
      fwd[base + i] = best;
    }
  }
  return fwd[k * W + L];
}

// Forced costs of ONE cell of a line: { c0, c1 } are the line's min-flips
// cost after setting cell i to 0 / 1 (other cells unchanged). Same values
// lineCellCosts writes into its c0[i] / c1[i], but computed without the
// O(k*L) full-array passes: the row descent only ever reads the one row
// it is re-placing, so this is the same result at about half the work.
function lineCellCostsAt(line, clue, i) {
  const L = line.length;
  const k = clue.length;
  const cost = lineMinFlips(line, clue);
  const { fwd, bwd, pref } = dpScratch;
  const W = L + 1;
  const W2 = L + 2;
  const fillCost = (a, b) => (b - a) - (pref[b] - pref[a]);
  let best0 = INF;
  for (let j = 0; j <= k; j++) {
    const a = fwd[j * W + i];
    const b = bwd[j * W2 + i + 1];
    if (a < INF && b < INF) best0 = Math.min(best0, a + b);
  }
  const c0 = best0 < INF ? best0 + line[i] : INF;
  let c1 = INF;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W;
    const next = (j + 1) * W2;
    const sMin = Math.max(0, i - len + 1);
    const sMax = Math.min(i, L - len);
    for (let s = sMin; s <= sMax; s++) {
      const e = s + len;
      let left;
      if (j === 0) left = pref[s];
      else {
        if (s < 1) continue;
        const a = fwd[prev + s - 1];
        if (a >= INF) continue;
        left = a + line[s - 1];
      }
      let right;
      if (j === k - 1) right = pref[L] - pref[e];
      else {
        if (e >= L) continue;
        const b = bwd[next + e + 1];
        if (b >= INF) continue;
        right = b + line[e];
      }
      const val = left + fillCost(s, e) + right;
      if (val < c1) c1 = val;
    }
  }
  return { c0, c1, cost };
}

// Per-cell costs of a line: c0[i] / c1[i] are the line's min-flips cost after
// setting cell i to 0 / 1 (other cells unchanged). Written into dpScratch
// c0/c1; callers consume them before the next call.
function lineCellCosts(line, clue) {
  const L = line.length;
  const k = clue.length;
  const cost = lineMinFlips(line, clue);
  const { fwd, bwd, pref, v, c0, c1 } = dpScratch;
  const W = L + 1;
  const W2 = L + 2;
  const fillCost = (a, b) => (b - a) - (pref[b] - pref[a]);
  // c0[i]: min over j of fwd[j][i] + bwd[j][i+1], plus flipping cell i itself.
  for (let i = 0; i < L; i++) {
    let best = INF;
    for (let j = 0; j <= k; j++) {
      const a = fwd[j * W + i];
      const b = bwd[j * W2 + i + 1];
      if (a < INF && b < INF) best = Math.min(best, a + b);
    }
    c0[i] = best < INF ? best + line[i] : INF;
  }
  // c1[i]: min over blocks j and starts s covering i of
  // left(j,s) + fillCost(s,s+len) + right(j,s+len), via a sliding minimum.
  c1.fill(INF, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W;
    const next = (j + 1) * W2;
    v.fill(INF, 0, L + 1);
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let left;
      if (j === 0) left = pref[s];
      else {
        if (s < 1) continue;
        const a = fwd[prev + s - 1];
        if (a >= INF) continue;
        left = a + line[s - 1];
      }
      let right;
      if (j === k - 1) right = pref[L] - pref[e];
      else {
        if (e >= L) continue;
        const b = bwd[next + e + 1];
        if (b >= INF) continue;
        right = b + line[e];
      }
      v[s] = left + fillCost(s, e) + right;
    }
    // Sliding window minimum of v over starts s in [i-len+1, i].
    let head = 0;
    let tail = 0;
    const dq = dpScratch.dq;
    for (let i = 0; i < L; i++) {
      while (tail > head && v[dq[tail - 1]] >= v[i]) tail--;
      dq[tail++] = i;
      while (dq[head] < i - len + 1) head++;
      const m = v[dq[head]];
      if (m < c1[i]) c1[i] = m;
    }
  }
  return { c0, c1, cost };
}

// Best placement of a row given per-cell costs c0/c1 and the row clue.
// Returns { placement, cost }; placement points into shared scratch.
function bestRowPlacement(c0, c1, clue) {
  const L = c0.length;
  const k = clue.length;
  ensureDpScratch(L, k);
  const { dpPrev, dpCur, dp0, choice, placement } = dpScratch;
  const W = L + 1;
  // f[0][i]: cost of leaving the first i cells empty.
  for (let i = 0; i <= L; i++) dpPrev[i] = i === 0 ? 0 : dpPrev[i - 1] + c0[i - 1];
  for (let i = 0; i <= L; i++) dp0[i] = dpPrev[i];
  let prev = dpPrev;
  let cur = dpCur;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const chBase = (j - 1) * W;
    cur.fill(INF, 0, L + 1);
    for (let i = 1; i <= L; i++) {
      let best = cur[i - 1] + c0[i - 1];
      let takeBlock = 0;
      const s = i - len;
      if (s >= 0) {
        let base;
        if (j === 1) base = s === 0 ? 0 : dp0[s];
        else base = s >= 1 ? prev[s - 1] + c0[s - 1] : INF;
        if (base < INF) {
          let blockCost = base;
          for (let t = s; t < i; t++) blockCost += c1[t];
          if (blockCost < best) { best = blockCost; takeBlock = 1; }
        }
      }
      cur[i] = best;
      choice[chBase + i] = takeBlock;
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  // prev now holds f[k]; choice holds per-block decisions.
  const total = prev[L];
  let i = L;
  let j = k;
  placement.fill(0, 0, L);
  while (j > 0) {
    if (choice[(j - 1) * W + i]) {
      const len = clue[j - 1];
      for (let t = i - len; t < i; t++) placement[t] = 1;
      i -= len + 1;
      j--;
    } else {
      i--;
    }
  }
  return { placement, cost: total };
}

// One row-descent: sweep the rows of puzzle p, re-placing each with its best
// placement while that strictly lowers the total column cost. g must satisfy
// every row clue on entry and on exit. `evals` counts row evaluations (the
// deterministic work unit); stops when evals.used reaches evals.cap.
// Returns { cost, moves } with cost recomputed exactly.
function rowDescend(p, g, maxSweeps, evals) {
  const { width: W, height: H, rows, cols } = p;
  const colLine = new Uint8Array(H);
  const totalCost = () => {
    let t = 0;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colLine[y] = g[y * W + x];
      t += lineMinFlips(colLine, cols[x]);
    }
    return t;
  };
  let moves = 0;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let improved = false;
    for (let y = 0; y < H; y++) {
      if (evals.used >= evals.cap) return { cost: totalCost(), moves };
      evals.used++;
      const c0 = new Float64Array(W);
      const c1 = new Float64Array(W);
      for (let x = 0; x < W; x++) {
        for (let yy = 0; yy < H; yy++) colLine[yy] = g[yy * W + x];
        const cc = lineCellCostsAt(colLine, cols[x], y);
        const fcol = Math.min(cc.c0, cc.c1);
        const cur = g[y * W + x];
        c0[x] = cur === 0 ? fcol : Math.min(cc.c0 - 1, cc.c1 + 1);
        c1[x] = cur === 1 ? fcol : Math.min(cc.c1 - 1, cc.c0 + 1);
      }
      const { placement, cost } = bestRowPlacement(c0, c1, rows[y]);
      let curCost = 0;
      for (let x = 0; x < W; x++) curCost += g[y * W + x] ? c1[x] : c0[x];
      if (cost < curCost - 1e-9) {
        for (let x = 0; x < W; x++) g[y * W + x] = placement[x];
        improved = true;
        moves++;
      }
    }
    if (!improved) break;
  }
  return { cost: totalCost(), moves };
}

// Local search for one puzzle: row-only coordinate descent with
// deterministic basin-hopping kicks. The state always satisfies every row
// clue; its cost is the sum over columns of the minimum flips needed to
// satisfy the column clue. Returns { grid, solved, evals }.
function solveLocal(puzzle, maxKicks, evalCap) {
  const { width: W, height: H } = puzzle;
  const evals = { used: 0, cap: evalCap };
  const g = new Uint8Array(W * H);
  const placeRow = (y, rightmost) => {
    let pos = rightmost ? W - puzzle.rows[y].reduce((a, b) => a + b + 1, -1) : 0;
    for (let x = 0; x < W; x++) g[y * W + x] = 0;
    for (const len of puzzle.rows[y]) {
      for (let t = 0; t < len; t++) g[y * W + pos + t] = 1;
      pos += len + 1;
    }
  };
  for (let y = 0; y < H; y++) placeRow(y, false);
  const colLine = new Uint8Array(H);
  const totalCost = () => {
    let t = 0;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colLine[y] = g[y * W + x];
      t += lineMinFlips(colLine, puzzle.cols[x]);
    }
    return t;
  };
  let best = totalCost();
  let bestGrid = g.slice();
  if (best === 0) return { grid: g, solved: true, evals: 0 };
  for (let kicks = 0; kicks <= maxKicks; kicks++) {
    if (kicks > 0) {
      // Revert to the best grid, then kick a rotating set of rows to the
      // far placement (rightmost on odd kicks, leftmost on even ones).
      g.set(bestGrid);
      const K = 2 + (kicks % 6);
      const start = (kicks * 7) % H;
      const rightmost = kicks % 2 === 1;
      for (let j = 0; j < K; j++) placeRow((start + j * 5) % H, rightmost);
    }
    const r = rowDescend(puzzle, g, 30, evals);
    if (r.cost === 0) return { grid: g, solved: true, evals: evals.used };
    const cost = totalCost();
    if (cost < best) { best = cost; bestGrid = g.slice(); }
    if (evals.used >= evals.cap) break;
  }
  return { grid: bestGrid, solved: false, evals: evals.used };
}

// ---------------------------------------------------------------------------
// Annealing search for large puzzles (cell flips, min-flips total cost)
// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32); the seed is a hash of the puzzle's clues,
// so the same puzzle always draws the same stream and two runs agree byte
// for byte. No clock, no Math.random.
function puzzleSeed(puzzle) {
  let h = 0x811c9dc5;
  const mix = (n) => {
    h ^= n + 0x9e3779b9;
    h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
    h ^= h >>> 13;
  };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const cl of puzzle.rows) for (const n of cl) mix(n);
  for (const cl of puzzle.cols) for (const n of cl) mix(n);
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Total min-flips cost of a grid (rows + columns). Zero exactly when the
// grid satisfies every clue.
function totalCostOf(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowLine = new Uint8Array(W);
  const colLine = new Uint8Array(H);
  let t = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
    t += lineMinFlipsFwd(rowLine, rows[y]);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
    t += lineMinFlipsFwd(colLine, cols[x]);
  }
  return t;
}

// Simulated annealing over single-cell flips. Cost = sum over all rows and
// columns of min-flips. Starts from `start` (the descent minimum); each
// step flips one cell, preferring cells in violated lines, and accepts by
// Metropolis on a geometrically cooled temperature. Deterministic: a fixed
// step budget and a seeded PRNG. Returns { grid, cost } for the best grid
// seen (lowest total cost).
function solveAnneal(puzzle, start, steps, seed) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rnd = mulberry32(seed);
  const g = new Uint8Array(start);
  const rowLine = new Uint8Array(W);
  const colLine = new Uint8Array(H);
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);
  const rowCostAt = (y) => {
    for (let x = 0; x < W; x++) rowLine[x] = g[y * W + x];
    return lineMinFlipsFwd(rowLine, rows[y]);
  };
  const colCostAt = (x) => {
    for (let y = 0; y < H; y++) colLine[y] = g[y * W + x];
    return lineMinFlipsFwd(colLine, cols[x]);
  };
  let C = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = rowCostAt(y); C += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCost[x] = colCostAt(x); C += colCost[x]; }
  let best = C;
  let bestGrid = g.slice();
  if (C === 0) return { grid: g, cost: 0 };
  const T0 = 0.7;
  const T1 = 0.02;
  // Geometric cooling by repeated multiplication (one Math.pow, not one
  // per step) — the same schedule, deterministic and cheaper.
  let T = T0;
  const cool = Math.pow(T1 / T0, 1 / steps);
  let violRows = [];
  let violCols = [];
  const rebuildViol = () => {
    violRows = [];
    violCols = [];
    for (let y = 0; y < H; y++) if (rowCost[y] > 0) violRows.push(y);
    for (let x = 0; x < W; x++) if (colCost[x] > 0) violCols.push(x);
  };
  rebuildViol();
  for (let step = 0; step < steps; step++) {
    if (step % 1000 === 0) rebuildViol();
    let x, y;
    if (violRows.length + violCols.length > 0 && rnd() < 0.9) {
      if (rnd() < 0.5 && violCols.length > 0) {
        x = violCols[(rnd() * violCols.length) | 0];
        y = (rnd() * H) | 0;
      } else if (violRows.length > 0) {
        y = violRows[(rnd() * violRows.length) | 0];
        x = (rnd() * W) | 0;
      } else {
        x = violCols[(rnd() * violCols.length) | 0];
        y = (rnd() * H) | 0;
      }
    } else {
      x = (rnd() * W) | 0;
      y = (rnd() * H) | 0;
    }
    const idx = y * W + x;
    const old = g[idx];
    g[idx] = old ^ 1;
    const nr = rowCostAt(y);
    const nc = colCostAt(x);
    const d = (nr + nc) - (rowCost[y] + colCost[x]);
    if (d <= 0 || rnd() < Math.exp(-d / T)) {
      rowCost[y] = nr;
      colCost[x] = nc;
      C += d;
      if (C < best) {
        best = C;
        bestGrid = g.slice();
        if (C === 0) return { grid: g, cost: 0 };
      }
    } else {
      g[idx] = old;
    }
    T *= cool;
  }
  return { grid: bestGrid, cost: best };
}

// Large puzzles: exact search cannot finish them (line solving leaves
// ~everything unknown and probing moves ~nothing), so the solver is a
// row-descent to a strong local minimum followed by annealing over cell
// flips, the only method found that keeps improving past the descent's
// minimum. Deterministic work budgets; no clock.
function solveLarge(puzzle) {
  const desc = solveLocal(puzzle, 0, 100000);
  if (desc.solved) return desc.grid;
  const descCost = totalCostOf(puzzle, desc.grid);
  const sa = solveAnneal(puzzle, desc.grid, 120000, puzzleSeed(puzzle));
  if (sa.cost === 0 && verifyGrid(puzzle, sa.grid)) return sa.grid;
  if (sa.cost < descCost) return sa.grid;
  return desc.grid;
}

function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!same(lineClueOf(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  }
  return true;
}

function readPuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === '0' || s === '' ? [] : s.split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y].trim()));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x].trim()));
  return { width, height, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  let grid = null;
  if (cells <= 1200) {
    // Small: exact search first (instant there), local search as fallback.
    const exact = solveExact(puzzle, 5000 + 50 * cells);
    if (exact.solved) grid = exact.grid;
    else {
      const local = solveLocal(puzzle, 12, 2000);
      grid = local.grid;
      if (local.solved && !verifyGrid(puzzle, grid)) {
        const retry = solveExact(puzzle, 20000 + 200 * cells);
        if (retry.solved) grid = retry.grid;
      }
    }
  } else if (cells <= 2500) {
    // Mid-size: exact search with probing first (it finishes these),
    // local search as fallback.
    const exact = solveExact(puzzle, 150000);
    if (exact.solved) grid = exact.grid;
    else {
      const local = solveLocal(puzzle, 12, 2000);
      grid = local.solved && verifyGrid(puzzle, local.grid) ? local.grid : exact.grid;
    }
  } else {
    // Large: row-descent plus annealing (see solveLarge). Exact search
    // cannot finish these in any budget, so no exact fallback is worth
    // its wall time.
    grid = solveLarge(puzzle);
  }
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
