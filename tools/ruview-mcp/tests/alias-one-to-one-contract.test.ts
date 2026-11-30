/**
 * Offline one-to-one TOOL_ALIASES contract (ADR-264 deprecation cycle).
 *
 * Reads the committed src/index.ts as text — no imports from src, no MCP SDK,
 * no Zod, no sensing server, no build. The router resolves aliases with
 * `TOOL_ALIASES[rawName] ?? rawName`, so the map must be injective as well as
 * have unique keys: two legacy names sharing a canonical target would make
 * the deprecation-cycle mapping ambiguous and impossible to audit safely.
 *
 * Assertions use only Node's built-in `node:assert/strict` (dependency-free);
 * Jest supplies only `describe`/`it` so this runs with the existing suite.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const source = readFileSync(resolve(process.cwd(), "src/index.ts"), "utf-8");

const OPEN = "export const TOOL_ALIASES: Record<string, string> = {";
const start = source.indexOf(OPEN);
assert.notEqual(start, -1, "missing TOOL_ALIASES declaration in src/index.ts");
const blockStart = start + OPEN.length;
const end = source.indexOf("\n};", blockStart);
assert.notEqual(end, -1, "unterminated TOOL_ALIASES declaration");
const block = source.slice(blockStart, end);

/** Every `"legacy": "canonical"` line, in source order, with its line number. */
const entries: Array<{ key: string; target: string; line: number }> = [];
for (const match of block.matchAll(/^\s*"([^"]+)"\s*:\s*"([^"]+)"\s*,?\s*$/gm)) {
  if (match[1] !== undefined && match[2] !== undefined) {
    entries.push({
      key: match[1],
      target: match[2],
      line: source.slice(0, blockStart + (match.index ?? 0)).split("\n").length,
    });
  }
}

describe("TOOL_ALIASES one-to-one contract (offline)", () => {
  it("has unique alias keys and unique alias targets (injective mapping)", () => {
    assert.ok(entries.length > 0, "expected at least one TOOL_ALIASES entry");

    const keysByLine = new Map<string, number>();
    const duplicateKeys: string[] = [];
    for (const { key, line } of entries) {
      const first = keysByLine.get(key);
      if (first !== undefined) {
        duplicateKeys.push(`${key} (lines ${first}, ${line})`);
      } else {
        keysByLine.set(key, line);
      }
    }
    assert.deepEqual(
      duplicateKeys,
      [],
      "duplicate TOOL_ALIASES keys make router lookup ambiguous"
    );

    const targetsByLine = new Map<string, number>();
    const duplicateTargets: string[] = [];
    for (const { target, line } of entries) {
      const first = targetsByLine.get(target);
      if (first !== undefined) {
        duplicateTargets.push(`${target} (lines ${first}, ${line})`);
      } else {
        targetsByLine.set(target, line);
      }
    }
    assert.deepEqual(
      duplicateTargets,
      [],
      "two aliases must not share a target (one-to-one mapping)"
    );

    // Make the one-to-one invariant explicit: both sides are bijective with
    // the entry list, so alias -> canonical resolution is unambiguous.
    assert.equal(new Set(entries.map((entry) => entry.key)).size, entries.length);
    assert.equal(
      new Set(entries.map((entry) => entry.target)).size,
      entries.length
    );
  });
});
