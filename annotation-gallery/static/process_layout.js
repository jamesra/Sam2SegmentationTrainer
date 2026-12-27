/*
 * The converter's process / branch layout: the cards of one structure placed by how their locations are linked.
 * A pure function so the node tests can load this file on its own.
 *
 * Words: a *process* is a string of linked locations that each have one or two links; a *branch* is a location with
 * three or more. Each tree of processes and branches is laid out from its largest branch (the root):
 *   - the root ends its row (nothing to its right on that row);
 *   - the processes attached to it are columns to its left, longest leftmost, the end that touches the root on the root's
 *     row, the rest running up when the process lies above the root in Z (smaller Z), down otherwise;
 *   - a process that ends in another branch puts that branch at the end of its column; the branch's remaining processes
 *     become columns at the branch's column or to its right (never left of it), above or below the branch's row, and
 *     nothing is placed right of the branch on its row;
 *   - a column is as wide as its widest card.
 * Trees stack top to bottom (most cards first), then unbranched strings as columns, then unlinked cards in Z order.
 * Locations that are approved or rejected drop out: a process whose cards are all done, and a done branch left with
 * no process other than the one that reaches it.
 *
 * Then, outside in, a process with a free end snakes from its first card that has nothing to its left or right: it
 * runs on `snakeHeight` cards (as many rows as fit on the screen), steps two columns sideways into the empty side (one turn card in the empty column
 * between), runs back, and so on; bands of layers, as wide as the screen's shape asks for (narrower where space is
 * short), are one empty row apart. A snake must land on empty cells touching no other process's card; after each one
 * the rows left empty are removed, so the block closes up. Neighbours along the process stay touching. Before that,
 * islands (groups touching no other card) move into empty places in busy rows, and long straight runs through rows
 * holding nothing else fold sideways in horizontal layers (condenseBlock).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ProcessLayout = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /**
   * @param {{cards: {id: string|number, z: number, area?: number, w?: number, h?: number, done?: boolean}[],
   *          links: [string|number, string|number][], maxColumns?: number, aspect?: number}} input
   *   `w` and `h` are the card's size in grid cells (default 1); `done` is true once the card is approved or rejected;
   *   `maxColumns` is how wide unlinked cards may wrap; `aspect` is the screen's width over its height in grid cells
   *   (default 16/9), the shape a snake aims for; `snakeHeight` is how many card rows fit on the screen (default 5), the
   *   height of a snake's layers so a whole band can be seen without scrolling up and down.
   * @returns {{cells: {id: string, row: number, col: number, w: number, h: number, group: number, kind: string}[],
   *            columns: number, totalRows: number}}
   *   `group` is the process number (-1 for a branch or an unlinked card); `cells` are in reading order.
   */
  function layoutProcesses(input) {
    const maxColumns = Math.max(1, Number(input.maxColumns) || 1);
    // Chosen by eye: the default screen shape is 16:9 (width over height) when the caller gives none.
    const aspect = Number(input.aspect) > 0 ? Number(input.aspect) : 16 / 9;
    const snakeHeight = Math.max(1, Math.floor(Number(input.snakeHeight)) || SNAKE_HEIGHT);
    const { cardById, trees, strings, leftovers } = analyseLinks(input);
    const cells = [];
    let bottom = 0;
    let columns = 1;

    const place = (list) => {
      const top = Math.min(...list.map((cell) => cell.row));
      for (const cell of list) {
        cell.row += bottom - top;
        cells.push(cell);
        columns = Math.max(columns, cell.col + cell.w);
      }
      bottom = Math.max(...list.map((cell) => cell.row + cell.h));
    };

    for (const tree of trees) {
      place(snakeProcesses(condenseBlock(layoutTree(tree, cardById), tree.processes, maxColumns), tree.processes, aspect, snakeHeight));
    }

    // Unbranched strings: columns, longest first, each running down from its lower-Z end.
    if (strings.length) {
      let col = 0;
      const list = [];
      for (const component of strings) {
        const p = component.processes[0];
        const nodes = p.nodes.slice();
        if (cardById.get(nodes[0]).z > cardById.get(nodes[nodes.length - 1]).z) {
          nodes.reverse();
        }
        const width = Math.max(...nodes.map((id) => cardById.get(id).w));
        let row = 0;
        for (const id of nodes) {
          const card = cardById.get(id);
          list.push({ id, row, col, w: card.w, h: card.h, group: p.index, kind: "process" });
          row += card.h;
        }
        col += width;
      }
      place(snakeProcesses(condenseBlock(list, [], maxColumns), strings.map((component) => component.processes[0]), aspect, snakeHeight));
    }

    // Unlinked cards, and branches left with nothing attached, in Z order wrapping at maxColumns.
    if (leftovers.length) {
      const list = [];
      let row = 0;
      let col = 0;
      let rowHeight = 1;
      for (const id of leftovers) {
        const card = cardById.get(id);
        if (col > 0 && col + card.w > maxColumns) {
          row += rowHeight;
          col = 0;
          rowHeight = 1;
        }
        list.push({ id, row, col, w: card.w, h: card.h, group: -1, kind: "single" });
        col += card.w;
        rowHeight = Math.max(rowHeight, card.h);
      }
      place(list);
    }

    cells.sort((a, b) => a.row - b.row || a.col - b.col);
    return { cells, columns, totalRows: bottom };
  }

  /**
   * The link analysis both layouts share (this one and static/hv_layout.js): processes, branches, the pruning of done
   * cards, and the components. `trees` have branches, largest first; `strings` are unbranched processes of two or more
   * cards, longest first; `leftovers` are unlinked cards and branches left with nothing attached, in Z order.
   * @returns {{cardById: Map<string, {id: string, z: number, area: number, w: number, h: number, done: boolean}>,
   *            trees: {branches: string[], processes: {index: number, nodes: string[], ends: (string|null)[]}[],
   *                    bridges: [string, string][]}[],
   *            strings: object[], leftovers: string[]}}
   */
  function analyseLinks(input) {
    const cardById = new Map();
    for (const card of input.cards || []) {
      cardById.set(String(card.id), {
        id: String(card.id),
        z: Number(card.z) || 0,
        area: Number(card.area) || 0,
        w: Math.max(1, Number(card.w) || 1),
        h: Math.max(1, Number(card.h) || 1),
        done: Boolean(card.done),
      });
    }

    // Links among the cards, each once. A location that has no card (an annotation type that is not converted) is
    // skipped over: the cards on either side of it are linked to each other, so a string of mixed types is still
    // one process of the types that are shown. An omitted junction links its neighbours in a chain, in id order.
    const everyone = new Map();
    const touch = (id) => {
      if (!everyone.has(id)) {
        everyone.set(id, new Set());
      }
      return everyone.get(id);
    };
    for (const id of cardById.keys()) {
      touch(id);
    }
    for (const [a, b] of input.links || []) {
      const x = String(a);
      const y = String(b);
      if (x !== y) {
        touch(x).add(y);
        touch(y).add(x);
      }
    }
    const omittedIds = [...everyone.keys()].filter((id) => !cardById.has(id)).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    for (const id of omittedIds) {
      const around = [...everyone.get(id)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      for (const other of around) {
        everyone.get(other).delete(id);
      }
      for (let i = 0; i + 1 < around.length; i++) {
        everyone.get(around[i]).add(around[i + 1]);
        everyone.get(around[i + 1]).add(around[i]);
      }
      everyone.delete(id);
    }
    const neighbours = everyone;

    const isBranch = (id) => neighbours.get(id).size >= 3;
    const byId = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

    // Processes: maximal strings of non-branch cards, in order along the string.
    const processes = [];
    const seen = new Set();
    const ids = [...cardById.keys()].sort(byId);
    for (const start of ids) {
      if (isBranch(start) || seen.has(start)) {
        continue;
      }
      const members = new Set();
      const stack = [start];
      while (stack.length) {
        const id = stack.pop();
        if (members.has(id)) {
          continue;
        }
        members.add(id);
        for (const next of neighbours.get(id)) {
          if (!isBranch(next) && !members.has(next)) {
            stack.push(next);
          }
        }
      }
      for (const id of members) {
        seen.add(id);
      }
      const inside = (id) => [...neighbours.get(id)].filter((next) => members.has(next));
      // A string starts at a card with at most one neighbour inside it; a ring starts anywhere.
      const first = [...members].sort(byId).find((id) => inside(id).length <= 1) || [...members].sort(byId)[0];
      const nodes = [first];
      const used = new Set(nodes);
      for (;;) {
        const next = inside(nodes[nodes.length - 1]).filter((id) => !used.has(id)).sort(byId)[0];
        if (next === undefined) {
          break;
        }
        nodes.push(next);
        used.add(next);
      }
      const branchNeighbours = (id) => [...neighbours.get(id)].filter(isBranch).sort(byId);
      let endA = null;
      let endB = null;
      if (nodes.length === 1) {
        [endA = null, endB = null] = branchNeighbours(nodes[0]);
      } else {
        endA = branchNeighbours(nodes[0])[0] ?? null;
        endB = branchNeighbours(nodes[nodes.length - 1])[0] ?? null;
      }
      processes.push({ index: processes.length, nodes, ends: [endA, endB] });
    }

    // Branches linked straight to branches have no cards between them.
    const bridges = [];
    for (const id of ids) {
      if (!isBranch(id)) {
        continue;
      }
      for (const next of [...neighbours.get(id)].sort(byId)) {
        if (isBranch(next) && id < next) {
          bridges.push([id, next]);
        }
      }
    }

    // Prune what is done.
    const live = processes.filter((p) => !p.nodes.every((id) => cardById.get(id).done));
    const liveBridges = bridges.slice();
    const removedBranches = new Set();
    const attachments = (branch) =>
      live.filter((p) => p.ends.includes(branch)).length + liveBridges.filter((pair) => pair.includes(branch)).length;
    for (let changed = true; changed; ) {
      changed = false;
      for (const id of ids) {
        if (!isBranch(id) || removedBranches.has(id) || !cardById.get(id).done || attachments(id) > 1) {
          continue;
        }
        removedBranches.add(id);
        for (const p of live) {
          p.ends = p.ends.map((end) => (end === id ? null : end));
        }
        for (let i = liveBridges.length - 1; i >= 0; i--) {
          if (liveBridges[i].includes(id)) {
            liveBridges.splice(i, 1);
          }
        }
        changed = true;
      }
    }
    const branches = ids.filter((id) => isBranch(id) && !removedBranches.has(id));

    // Items (live processes, branches, bridges) joined into components.
    const parent = new Map();
    const find = (x) => {
      while (parent.get(x) !== x) {
        parent.set(x, parent.get(parent.get(x)));
        x = parent.get(x);
      }
      return x;
    };
    const union = (a, b) => parent.set(find(a), find(b));
    for (const id of branches) {
      parent.set(`b:${id}`, `b:${id}`);
    }
    for (const p of live) {
      parent.set(`p:${p.index}`, `p:${p.index}`);
    }
    for (const p of live) {
      for (const end of p.ends) {
        if (end !== null) {
          union(`p:${p.index}`, `b:${end}`);
        }
      }
    }
    for (const [a, b] of liveBridges) {
      union(`b:${a}`, `b:${b}`);
    }
    const components = new Map();
    const componentOf = (key) => {
      const rootKey = find(key);
      if (!components.has(rootKey)) {
        components.set(rootKey, { branches: [], processes: [], bridges: [] });
      }
      return components.get(rootKey);
    };
    for (const id of branches) {
      componentOf(`b:${id}`).branches.push(id);
    }
    for (const p of live) {
      componentOf(`p:${p.index}`).processes.push(p);
    }
    for (const pair of liveBridges) {
      componentOf(`b:${pair[0]}`).bridges.push(pair);
    }

    const sizeOf = (component) =>
      component.branches.length + component.processes.reduce((sum, p) => sum + p.nodes.length, 0);
    const ordered = [...components.values()].sort((a, b) => sizeOf(b) - sizeOf(a));
    const trees = ordered.filter((c) => c.branches.length > 0);
    const strings = ordered
      .filter((c) => c.branches.length === 0 && sizeOf(c) > 1)
      .sort((a, b) => sizeOf(b) - sizeOf(a));
    const singles = ordered.filter((c) => c.branches.length === 0 && sizeOf(c) === 1).map((c) => c.processes[0].nodes[0]);
    // A done-but-kept branch whose attachments all vanished is a single too (it has no component entry above).
    const placedBranches = new Set(trees.flatMap((c) => c.branches));
    const leftovers = [
      ...singles,
      ...branches.filter((id) => !placedBranches.has(id)),
    ].sort((a, b) => cardById.get(a).z - cardById.get(b).z || byId(a, b));
    return { cardById, trees, strings, leftovers };
  }

  // Layout heuristics chosen by eye: SNAKE_HEIGHT (default snake height in card rows) and MIN_SNAKE (shortest process
  // that snakes).
  const SNAKE_HEIGHT = 5;
  // A process this short or shorter never snakes: one layer and a turn would gain nothing.
  const MIN_SNAKE = 6;

  /**
   * Where the i-th card of a snake goes, relative to its first card: `layers` columns of `height` cards per band, two
   * columns apart with one turn card between, alternating outward and back; bands one empty row apart (one turn card in
   * it), alternating sideways direction. `out` is +1 for a bottom tail (outward = down), -1 for a top tail; `side` is
   * +1 to snake rightwards first, -1 leftwards.
   */
  function snakeSpot(i, height, layers, out, side) {
    const perBand = layers * height + (layers - 1) + 1;
    const band = Math.floor(i / perBand);
    const k = i % perBand;
    const bandSide = band % 2 === 0 ? side : -side;
    const bandTop = band * (height + 1); // rows outward from the first card
    const startCol = band % 2 === 0 ? 0 : side * 2 * (layers - 1);
    if (k === perBand - 1) {
      // The turn card in the empty row between this band and the next, below the band's last layer.
      return { dr: out * (bandTop + height), dc: startCol + bandSide * 2 * (layers - 1) };
    }
    const layer = Math.floor(k / (height + 1));
    const along = k % (height + 1);
    const layerCol = startCol + bandSide * 2 * layer;
    if (along === height) {
      // The turn card in the empty column, level with the end of this layer.
      const endRow = layer % 2 === 0 ? height - 1 : 0;
      return { dr: out * (bandTop + endRow), dc: layerCol + bandSide };
    }
    const row = layer % 2 === 0 ? along : height - 1 - along;
    return { dr: out * (bandTop + row), dc: layerCol };
  }

  /** Columns and rows a snake of `n` cards takes with `layers` per band. */
  function snakeSize(n, height, layers) {
    const perBand = layers * height + (layers - 1) + 1;
    const bands = Math.ceil(n / perBand);
    const width = bands > 1 ? 2 * layers - 1 : 2 * Math.ceil(n / (height + 1)) - 1;
    return { width: Math.max(1, width), height: bands * (height + 1) - 1 };
  }

  /** Removes the rows no card of the block uses, moving the rows below up. */
  function closeEmptyRows(list) {
    const used = new Set();
    for (const cell of list) {
      for (let r = cell.row; r < cell.row + cell.h; r++) {
        used.add(r);
      }
    }
    const rows = [...used].sort((x, y) => x - y);
    const shift = new Map();
    let next = rows[0];
    for (const r of rows) {
      shift.set(r, next);
      next += 1;
    }
    for (const cell of list) {
      cell.row = shift.get(cell.row);
    }
  }

  /** Cell at each grid position of a block, keyed "row,col". */
  function occupancy(list) {
    const at = new Map();
    for (const cell of list) {
      for (let r = cell.row; r < cell.row + cell.h; r++) {
        for (let c = cell.col; c < cell.col + cell.w; c++) {
          at.set(`${r},${c}`, cell);
        }
      }
    }
    return at;
  }

  // Layout heuristics chosen by eye: ISLAND_MAX (largest island that may be moved) and MIN_FOLD_RUN (shortest run of
  // lone rows that is folded).
  // An island this size or smaller may be moved (more would move a large part of the structure away from its branch).
  const ISLAND_MAX = 40;
  // A run of lone rows shorter than this is not folded.
  const MIN_FOLD_RUN = 8;

  /**
   * Makes room in one block before its processes snake. First, islands - groups of cards that touch no other card,
   * so moving them breaks no link - move out of rows where they keep another column's run from being alone, to the
   * nearest empty place in rows that are busy anyway, touching nothing. Then long straight runs of a process through
   * lone rows (rows holding that one card) fold sideways: horizontal layers up to a screen wide, an empty row between
   * layers with one turn card in it, entering and leaving in the run's column; the rows freed are removed, so what is
   * below moves up and still touches. Only processes between two branches fold: one with a free end snakes later
   * (snakeProcesses), which gains more, and a fold first would take the room it needs.
   */
  function condenseBlock(list, processes, maxColumns) {
    moveIslands(list);
    closeEmptyRows(list);
    const between = new Set(processes.filter((p) => p.ends[0] !== null && p.ends[1] !== null).map((p) => p.index));
    foldRuns(list, maxColumns, between);
    return list;
  }

  function moveIslands(list) {
    if (list.length < 3) {
      return;
    }
    const neighbours = (at, cell) => {
      const out = [];
      for (let r = cell.row; r < cell.row + cell.h; r++) {
        for (let c = cell.col; c < cell.col + cell.w; c++) {
          for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
            const other = at.get(`${r + dr},${c + dc}`);
            if (other && other !== cell) {
              out.push(other);
            }
          }
        }
      }
      return out;
    };
    const components = () => {
      const at = occupancy(list);
      const seen = new Set();
      const groups = [];
      for (const cell of list) {
        if (seen.has(cell)) {
          continue;
        }
        const group = [];
        const stack = [cell];
        seen.add(cell);
        while (stack.length) {
          const next = stack.pop();
          group.push(next);
          for (const other of neighbours(at, next)) {
            if (!seen.has(other)) {
              seen.add(other);
              stack.push(other);
            }
          }
        }
        groups.push(group);
      }
      return groups;
    };
    const groups = components();
    const rootCell = list.find((cell) => cell.root);
    const main = groups.find((group) => group.includes(rootCell)) || groups.reduce((a, b) => (b.length > a.length ? b : a));
    const islands = groups.filter((group) => group !== main && group.length <= ISLAND_MAX).sort((a, b) => b.length - a.length);
    const top = Math.min(...list.map((cell) => cell.row));
    const bottom = Math.max(...list.map((cell) => cell.row + cell.h - 1));
    const left = Math.min(...list.map((cell) => cell.col));
    const right = Math.max(...list.map((cell) => cell.col + cell.w - 1));

    for (const island of islands) {
      const mine = new Set(island);
      const at = occupancy(list);
      const othersInRow = new Map();
      for (const cell of list) {
        if (!mine.has(cell)) {
          for (let r = cell.row; r < cell.row + cell.h; r++) {
            othersInRow.set(r, (othersInRow.get(r) || 0) + 1);
          }
        }
      }
      // Worth moving only if it shares a row with at most one other card: there it keeps a run from being alone.
      const islandRows = new Set();
      for (const cell of island) {
        for (let r = cell.row; r < cell.row + cell.h; r++) {
          islandRows.add(r);
        }
      }
      if (![...islandRows].some((r) => (othersInRow.get(r) || 0) <= 1)) {
        continue;
      }
      const r0 = Math.min(...island.map((cell) => cell.row));
      const c0 = Math.min(...island.map((cell) => cell.col));
      const h = Math.max(...island.map((cell) => cell.row + cell.h)) - r0;
      const w = Math.max(...island.map((cell) => cell.col + cell.w)) - c0;
      const blocked = (r, c) => {
        const other = at.get(`${r},${c}`);
        return other !== undefined && !mine.has(other);
      };
      let best = null;
      for (let r = top; r + h - 1 <= bottom; r++) {
        let busy = true;
        for (let k = 0; k < h && busy; k++) {
          busy = (othersInRow.get(r + k) || 0) >= 2;
        }
        if (!busy) {
          continue;
        }
        for (let c = left; c + w - 1 <= right; c++) {
          const distance = Math.abs(r - r0) + Math.abs(c - c0);
          if ((r === r0 && c === c0) || (best && distance >= best.distance)) {
            continue;
          }
          let ok = true;
          for (const cell of island) {
            const rr = cell.row - r0 + r;
            const cc = cell.col - c0 + c;
            for (let y = rr - 1; y <= rr + cell.h && ok; y++) {
              for (let x = cc - 1; x <= cc + cell.w && ok; x++) {
                const corner = (y === rr - 1 || y === rr + cell.h) && (x === cc - 1 || x === cc + cell.w);
                if (!corner && blocked(y, x)) {
                  ok = false;
                }
              }
            }
            if (!ok) {
              break;
            }
          }
          if (ok) {
            best = { r, c, distance };
          }
        }
      }
      if (best) {
        for (const cell of island) {
          cell.row += best.r - r0;
          cell.col += best.c - c0;
        }
      }
    }
  }

  function foldRuns(list, maxColumns, groups) {
    for (let changed = true; changed; ) {
      changed = false;
      const byRow = new Map();
      for (const cell of list) {
        for (let r = cell.row; r < cell.row + cell.h; r++) {
          if (!byRow.has(r)) {
            byRow.set(r, []);
          }
          byRow.get(r).push(cell);
        }
      }
      const rows = [...byRow.keys()].sort((a, b) => a - b);
      // A run is cards alone in their rows, one under another in one column: processes between two branches, and the
      // branches between them (a branch alone in its row touches its other processes nowhere, so it can move too).
      const lone = (r) => {
        const here = byRow.get(r);
        if (!here || here.length !== 1 || here[0].w !== 1 || here[0].h !== 1) {
          return null;
        }
        const cell = here[0];
        return (cell.kind === "process" && groups.has(cell.group)) || cell.kind === "branch" ? cell : null;
      };
      const blockLeft = Math.min(...list.map((cell) => cell.col));
      const blockRight = Math.max(blockLeft + maxColumns - 1, ...list.map((cell) => cell.col + cell.w - 1));
      for (let i = 0; i < rows.length && !changed; i++) {
        const first = lone(rows[i]);
        if (!first) {
          continue;
        }
        const run = [first];
        for (let j = i + 1; j < rows.length; j++) {
          const cell = lone(rows[j]);
          const prev = run[run.length - 1];
          if (!cell || rows[j] !== prev.row + 1 || cell.col !== first.col) {
            break;
          }
          run.push(cell);
        }
        i += run.length - 1;
        if (run.length < MIN_FOLD_RUN) {
          continue;
        }
        // The first and last cards of the run stay where they are, so nothing in the busy rows beside them is touched.
        const inner = run.slice(1, -1);
        const col = first.col;
        const roomRight = blockRight - col;
        const roomLeft = col - blockLeft;
        const side = roomRight >= roomLeft ? 1 : -1;
        // The layer width that saves the most rows (an even number of layers, so the fold leaves in its column).
        let width = 0;
        let layers = 0;
        let saved = 1;
        for (let w = 3; w <= Math.min(maxColumns, Math.max(roomRight, roomLeft) + 1); w++) {
          let k = Math.floor((inner.length + 1) / (w + 1));
          if (k % 2 === 1) {
            k -= 1;
          }
          const gain = k * w + (k - 1) - (2 * k - 1);
          if (k >= 2 && gain > saved) {
            width = w;
            layers = k;
            saved = gain;
          }
        }
        if (!width) {
          continue;
        }
        const folded = layers * width + (layers - 1);
        const row0 = inner[0].row;
        inner.forEach((cell, k) => {
          if (k < folded) {
            const layer = Math.floor(k / (width + 1));
            const along = k % (width + 1);
            if (along < width) {
              cell.row = row0 + 2 * layer;
              cell.col = col + side * (layer % 2 === 0 ? along : width - 1 - along);
            } else {
              cell.row = row0 + 2 * layer + 1;
              cell.col = col + side * (layer % 2 === 0 ? width - 1 : 0);
            }
          } else {
            cell.row = row0 + 2 * layers - 1 + (k - folded);
            cell.col = col;
          }
        });
        closeEmptyRows(list);
        changed = true;
      }
    }
  }

  /**
   * Snakes the outer processes of one block (a tree, or the unbranched strings), outside in. A process qualifies when
   * one end is free (not a branch) and it is drawn as one straight column of one-cell cards. From its first card
   * (counting from the branch it hangs from) that has nothing to its left or right, it snakes into that side: it runs
   * on `height` cards, steps two columns sideways (one turn card in the empty column between), runs back, and so
   * on, in bands one empty row apart. A snake is accepted only where every card lands on an empty cell that touches no
   * card of another process; it tries the band width closest to `aspect` (columns over rows) first, then narrower
   * ones, then a later first card. After each snake, rows left empty are removed, so the block closes up before the
   * next process is tried. Cells change in place; the list is shifted right if a snake ran past column 0.
   * @param {object[]} list  the block's cells
   * @param {{nodes: string[], ends: (string|null)[]}[]} processes  the block's processes
   * @param {number} aspect
   * @param {number} height  cards per layer
   */
  function snakeProcesses(list, processes, aspect, height) {
    const cellById = new Map(list.map((cell) => [cell.id, cell]));
    const rootCell = list.find((cell) => cell.root);
    const centre = () => (rootCell ? rootCell.row : Math.min(...list.map((cell) => cell.row)));

    // Each candidate's cards from the inner end to the free end.
    const candidates = [];
    for (const p of processes) {
      if (p.ends[0] !== null && p.ends[1] !== null) {
        continue;
      }
      let nodes = p.nodes.slice();
      const cells = nodes.map((id) => cellById.get(id));
      if (cells.some((cell) => !cell || cell.w !== 1 || cell.h !== 1 || cell.col !== cells[0].col)) {
        continue;
      }
      // The free end is the outer end; with both ends free (a string), the end farther from the block's top.
      const reverse = p.ends[0] === null && p.ends[1] !== null
        ? true
        : p.ends[0] === null && p.ends[1] === null && cells[0].row > cells[cells.length - 1].row;
      if (reverse) {
        nodes = nodes.reverse();
      }
      candidates.push(nodes);
    }
    const outerReach = (nodes) => Math.abs(cellById.get(nodes[nodes.length - 1]).row - centre());
    candidates.sort((a, b) => outerReach(b) - outerReach(a) || b.length - a.length);

    const key = (row, col) => `${row},${col}`;
    for (const nodes of candidates) {
      const cells = nodes.map((id) => cellById.get(id));
      const n = cells.length;
      if (n <= Math.max(height + 1, MIN_SNAKE)) {
        continue;
      }
      const out = Math.sign(cells[n - 1].row - cells[0].row);
      const straight = cells.every((cell, i) => cell.col === cells[0].col && cell.row === cells[0].row + out * i);
      if (!out || !straight) {
        continue;
      }
      const own = new Set(nodes);
      const at = new Map();
      for (const cell of list) {
        for (let r = cell.row; r < cell.row + cell.h; r++) {
          for (let c = cell.col; c < cell.col + cell.w; c++) {
            at.set(key(r, c), cell.id);
          }
        }
      }
      const foreign = (row, col) => {
        const id = at.get(key(row, col));
        return id !== undefined && !own.has(id);
      };
      const col = cells[0].col;
      const blockLeft = Math.min(...list.map((cell) => cell.col));
      const blockRight = Math.max(...list.map((cell) => cell.col + cell.w - 1));
      // Each side's earliest snake that fits; the earlier one wins, a tie goes to the side with more room.
      const found = [];
      for (const side of [1, -1]) {
        for (let start = 0; start + height < n; start++) {
          const fit = trySnake(start, side);
          if (fit) {
            found.push({ ...fit, start, side, room: side > 0 ? blockRight - col : col - blockLeft });
            break;
          }
        }
      }
      found.sort((x, y) => x.start - y.start || y.room - x.room || y.side - x.side);
      if (found.length) {
        const { start, spots } = found[0];
        cells.slice(start).forEach((cell, i) => {
          cell.row = spots[i][0];
          cell.col = spots[i][1];
        });
        closeEmptyRows(list);
      }

      // The cells the snake from card `start` into `side` takes, or null when nothing fits there.
      function trySnake(start, side) {
        const length = n - start;
        const row0 = cells[start].row;
        if (foreign(row0, col + side)) {
          return null; // something beside this card on that side
        }
        // Band widths: the one closest to the screen's shape first, then narrower ones.
        const widths = [];
        // A band that another follows must end on an outward layer, so it has an odd number of layers.
        const fitsBands = (layers) => layers % 2 === 1 || length <= layers * height + (layers - 1) + 1;
        for (let layers = 2; layers <= Math.ceil(length / height) + 1; layers++) {
          if (!fitsBands(layers)) {
            continue;
          }
          const size = snakeSize(length, height, layers);
          widths.push({ layers, miss: Math.abs(Math.log(size.width / size.height / aspect)) });
        }
        widths.sort((x, y) => x.miss - y.miss || x.layers - y.layers);
        const best = widths.length ? widths[0].layers : 3;
        const order = [best];
        for (let layers = best - 1; layers >= 2; layers--) {
          if (fitsBands(layers)) {
            order.push(layers);
          }
        }
        for (const layers of order) {
          const spots = [];
          let ok = true;
          for (let i = 0; i < length && ok; i++) {
            const spot = snakeSpot(i, height, layers, out, side);
            const r = row0 + spot.dr;
            const c = col + spot.dc;
            const stays = r === cells[start + i].row && c === cells[start + i].col;
            if (foreign(r, c)) {
              ok = false;
            } else if (!stays && (foreign(r - 1, c) || foreign(r + 1, c) || foreign(r, c - 1) || foreign(r, c + 1))) {
              ok = false; // it would touch another process's card
            }
            spots.push([r, c]);
          }
          if (ok) {
            return { spots };
          }
        }
        return null;
      }
    }
    const left = Math.min(...list.map((cell) => cell.col));
    if (left < 0) {
      for (const cell of list) {
        cell.col -= left;
      }
    }
    return list;
  }

  /** One tree of processes and branches, rows relative (the caller shifts them), columns from 0. */
  function layoutTree(tree, cardById) {
    const cells = [];
    const occupied = new Set();
    const rightLimit = new Map(); // row -> first column that must stay empty (right of a branch)
    const key = (row, col) => `${row},${col}`;
    const area = (id) => cardById.get(id).area;
    const byId = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

    const rootId = [...tree.branches].sort((a, b) => area(b) - area(a) || byId(a, b))[0];
    const placed = new Set([rootId]);
    const where = new Map(); // branch id -> {row, col, width}
    const taken = new Set(); // process indices already laid out

    /** The cards a string will occupy from the branch outward: its nodes, then the branch it ends in if not placed yet. */
    const sequenceOf = (p, from) => {
      const nodes = p.nodes[0] !== undefined && p.ends[0] !== from && p.ends[1] === from ? p.nodes.slice().reverse() : p.nodes.slice();
      const far = p.ends[0] === from ? p.ends[1] : p.ends[0];
      const endBranch = far !== null && far !== from && !placed.has(far) ? far : null;
      return { nodes, endBranch };
    };
    const averageZ = (nodes, fallback) =>
      nodes.length ? nodes.reduce((sum, id) => sum + cardById.get(id).z, 0) / nodes.length : fallback;

    /** Rows each card of the sequence takes when the string runs from `startRow` in `dir` (-1 up, +1 down). */
    const rowsFor = (ids, startRow, dir) => {
      const out = [];
      let cursor = startRow;
      for (const id of ids) {
        const h = cardById.get(id).h;
        if (dir > 0) {
          out.push(cursor);
          cursor += h;
        } else {
          out.push(cursor - h + 1);
          cursor -= h;
        }
      }
      return out;
    };

    const fits = (ids, rows, col, width, endsInBranch, relaxed) => {
      for (let i = 0; i < ids.length; i++) {
        const h = cardById.get(ids[i]).h;
        for (let r = rows[i]; r < rows[i] + h; r++) {
          for (let c = col; c < col + width; c++) {
            if (occupied.has(key(r, c))) {
              return false;
            }
            if (!relaxed && rightLimit.has(r) && c >= rightLimit.get(r)) {
              return false;
            }
          }
        }
      }
      if (endsInBranch) {
        // The branch ends its row: nothing already placed to its right on that row.
        const last = ids.length - 1;
        for (let r = rows[last]; r < rows[last] + cardById.get(ids[last]).h; r++) {
          for (const cell of cells) {
            if (r >= cell.row && r < cell.row + cell.h && cell.col >= col + width) {
              return false;
            }
          }
        }
      }
      return true;
    };

    const put = (ids, rows, col, width, group, endBranch) => {
      ids.forEach((id, i) => {
        const card = cardById.get(id);
        const isEnd = endBranch !== null && i === ids.length - 1;
        cells.push({ id, row: rows[i], col, w: card.w, h: card.h, group: isEnd ? -1 : group, kind: isEnd ? "branch" : "process" });
        for (let r = rows[i]; r < rows[i] + card.h; r++) {
          for (let c = col; c < col + width; c++) {
            occupied.add(key(r, c));
          }
        }
      });
      if (endBranch !== null) {
        const last = ids.length - 1;
        const branchRow = rows[last];
        where.set(endBranch, { row: branchRow, col, width });
        for (let r = branchRow; r < branchRow + cardById.get(endBranch).h; r++) {
          rightLimit.set(r, Math.min(rightLimit.has(r) ? rightLimit.get(r) : Infinity, col + width));
        }
      }
    };

    // The strings attached to a branch that are not laid out yet, longest first.
    const attached = (branchId) => {
      const strings = [];
      for (const p of tree.processes) {
        if (!taken.has(p.index) && p.ends.includes(branchId)) {
          strings.push({ process: p, ...sequenceOf(p, branchId) });
        }
      }
      for (const pair of tree.bridges) {
        const other = pair[0] === branchId ? pair[1] : pair[1] === branchId ? pair[0] : null;
        if (other !== null && !placed.has(other)) {
          strings.push({ process: null, nodes: [], endBranch: other });
        }
      }
      const length = (s) => s.nodes.length + (s.endBranch !== null ? 1 : 0);
      return strings.sort((a, b) => length(b) - length(a) || byId(a.nodes[0] ?? a.endBranch, b.nodes[0] ?? b.endBranch));
    };

    const ids = (s) => (s.endBranch !== null ? [...s.nodes, s.endBranch] : s.nodes);

    // The root: its strings are columns to its left, side by side from column 0, touching the root's row (row 0).
    const rootStrings = attached(rootId);
    const rootRow = 0;
    let col = 0;
    for (const s of rootStrings) {
      if (s.process !== null && taken.has(s.process.index)) {
        continue;
      }
      if (s.endBranch !== null && placed.has(s.endBranch)) {
        s.endBranch = null; // reached already by another string: a ring, so this string just ends
      }
      const sequence = ids(s);
      if (!sequence.length) {
        continue;
      }
      if (s.process !== null) {
        taken.add(s.process.index);
      }
      const dir = averageZ(s.nodes.length ? s.nodes : [s.endBranch], cardById.get(rootId).z) < cardById.get(rootId).z ? -1 : 1;
      const width = Math.max(...sequence.map((id) => cardById.get(id).w));
      const rows = rowsFor(sequence, rootRow, dir);
      if (s.endBranch !== null) {
        placed.add(s.endBranch);
      }
      put(sequence, rows, col, width, s.process === null ? -1 : s.process.index, s.endBranch);
      col += width;
    }
    const rootCard = cardById.get(rootId);
    // `root` marks where the tree hangs from, so the viewer can open on it: the root sits right of its processes and
    // can start below the first rows, so the top-left of a wide tree may hold no card at all.
    cells.push({ id: rootId, row: rootRow, col, w: rootCard.w, h: rootCard.h, group: -1, kind: "branch", root: true });
    for (let r = rootRow; r < rootRow + rootCard.h; r++) {
      occupied.add(key(r, col));
      rightLimit.set(r, col + rootCard.w);
    }
    where.set(rootId, { row: rootRow, col, width: rootCard.w });

    // Every other branch in the order it was reached: its strings go at its column or to the right, above or below it.
    const queue = cells.filter((cell) => cell.kind === "branch" && cell.id !== rootId).map((cell) => cell.id);
    while (queue.length) {
      const branchId = queue.shift();
      const spot = where.get(branchId);
      const branch = cardById.get(branchId);
      for (const s of attached(branchId)) {
        if (s.process !== null && taken.has(s.process.index)) {
          continue;
        }
        if (s.endBranch !== null && placed.has(s.endBranch)) {
          s.endBranch = null;
        }
        const sequence = ids(s);
        if (!sequence.length) {
          continue;
        }
        const preferred = averageZ(s.nodes.length ? s.nodes : [s.endBranch], branch.z) < branch.z ? -1 : 1;
        const width = Math.max(...sequence.map((id) => cardById.get(id).w));
        const reach = Math.max(...cells.map((cell) => cell.col + cell.w), spot.col) + 1;
        // The closest free spot: start next to the branch and slide away from it a row at a time, in the preferred
        // direction first, trying every column from the branch's column rightwards (past the edge of what is placed
        // if need be) before sliding further. The row rule holds throughout.
        let found = null;
        const extent = (pick) => pick(...cells.map((cell) => cell.row + cell.h), ...cells.map((cell) => cell.row), spot.row);
        const tallest = extent(Math.max) - extent(Math.min) + sequence.length + 2;
        for (let slide = 0; slide <= tallest && !found; slide++) {
          for (const dir of [preferred, -preferred]) {
            const startRow = dir > 0 ? spot.row + branch.h + slide : spot.row - 1 - slide;
            const rows = rowsFor(sequence, startRow, dir);
            for (let at = spot.col; at <= reach; at++) {
              if (fits(sequence, rows, at, width, s.endBranch !== null, false)) {
                found = { rows, at };
                break;
              }
            }
            if (found) {
              break;
            }
          }
        }
        if (!found) {
          const dir = preferred;
          const rows = rowsFor(sequence, dir > 0 ? extent(Math.max) : extent(Math.min) - 1, dir);
          found = { rows, at: reach };
        }
        const { rows, at } = found;
        if (s.process !== null) {
          taken.add(s.process.index);
        }
        if (s.endBranch !== null) {
          placed.add(s.endBranch);
          queue.push(s.endBranch);
        }
        put(sequence, rows, at, width, s.process === null ? -1 : s.process.index, s.endBranch);
      }
    }
    return cells;
  }

  return { layoutProcesses, analyseLinks, snakeSpot, condenseBlock };
});
