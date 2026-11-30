/**
 * Offline advertised-tool-name contract (ADR-264).
 *
 * Reads the committed src/index.ts as text — no imports from src, no MCP SDK,
 * no Zod, no sensing server, no build. `tools/list` advertises `TOOLS` verbatim,
 * so every name in it must be a canonical `ruview_<snake_case>` identifier;
 * pre-ADR-264 dotted names belong only in the router-only TOOL_ALIASES map.
 *
 * Assertions use only Node's built-in `node:assert/strict` (dependency-free);
 * Jest supplies only `describe`/`it` so this runs with the existing suite.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const source = readFileSync(resolve(process.cwd(), "src/index.ts"), "utf-8");

/** Slice a top-level declaration by its opening and closing markers. */
function declaration(openMarker: string, closeMarker: string): string {
  const start = source.indexOf(openMarker);
  assert.notEqual(start, -1, `missing declaration: ${openMarker}`);
  const blockStart = start + openMarker.length;
  const end = source.indexOf(closeMarker, blockStart);
  assert.notEqual(end, -1, `unterminated declaration: ${openMarker}`);
  return source.slice(blockStart, end);
}

const toolsBlock = declaration("export const TOOLS: ToolDef[] = [", "\n];");
const aliasesBlock = declaration(
  "export const TOOL_ALIASES: Record<string, string> = {",
  "\n};"
);

/** Names advertised by tools/list: only `name:` fields inside TOOLS. */
const advertised: string[] = [];
for (const match of toolsBlock.matchAll(/^\s*name:\s*"([^"]+)"\s*,?\s*$/gm)) {
  if (match[1] !== undefined) advertised.push(match[1]);
}

/** Legacy dotted keys from the router-only alias map (leak-detection corpus). */
const legacyDotted: string[] = [];
for (const match of aliasesBlock.matchAll(
  /^\s*"([^"]+)"\s*:\s*"[^"]+"\s*,?\s*$/gm
)) {
  if (match[1] !== undefined) legacyDotted.push(match[1]);
}

/** Lower snake_case after the mandatory `ruview_` prefix. */
const SNAKE = /^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$/;

describe("advertised TOOLS names are ruview_<snake_case> (offline)", () => {
  it("advertises only ruview_-prefixed snake_case names, with no dotted/legacy leaks", () => {
    assert.ok(advertised.length > 0, "expected at least one advertised tool");
    assert.ok(
      legacyDotted.length > 0,
      "expected legacy dotted aliases for the leak check"
    );

    const missingPrefix = advertised.filter(
      (name) => !name.startsWith("ruview_")
    );
    assert.deepEqual(
      missingPrefix,
      [],
      "every advertised tool name must start with ruview_"
    );

    const notSnake = advertised.filter(
      (name) => !SNAKE.test(name.slice("ruview_".length))
    );
    assert.deepEqual(
      notSnake,
      [],
      "advertised names must be lower snake_case after ruview_ (no dots/hyphens/uppercase)"
    );

    // Non-vacuous: each alias key is a dotted legacy name, and none of those
    // dotted names may appear anywhere in the advertised TOOLS block.
    for (const dotted of legacyDotted) {
      assert.match(dotted, /\./, `expected a dotted legacy alias: ${dotted}`);
      assert.equal(
        toolsBlock.includes(`"${dotted}"`),
        false,
        `legacy dotted name leaked into advertised TOOLS: ${dotted}`
      );
    }
  });
});
