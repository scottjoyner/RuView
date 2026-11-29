/**
 * ADR-264 offline alias-resolution contract (no MCP SDK / sensing server).
 *
 * Reads src/index.ts as text and verifies the deprecation-cycle shim:
 *   - every TOOL_ALIASES entry is a legacy dotted key -> canonical `ruview_*`
 *     target,
 *   - every target is a tool actually registered in TOOLS,
 *   - no alias is orphaned (points at an unregistered / missing tool),
 *   - alias keys are unique and dotted names are never advertised in
 *     tools/list (aliases are router-only).
 *
 * Pure text inspection: nothing is imported from src, no SDK is installed,
 * no sensing server is contacted, and nothing is built. Only Node built-ins
 * and Jest's globals are required.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const source = readFileSync(resolve(process.cwd(), "src/index.ts"), "utf-8");

/** Slice a top-level declaration by its opening and closing lines. */
function declaration(openMarker: string, closeMarker: string): string {
  const start = source.indexOf(openMarker);
  if (start === -1) throw new Error(`Missing declaration: ${openMarker}`);
  const end = source.indexOf(closeMarker, start + openMarker.length);
  if (end === -1) throw new Error(`Unterminated declaration: ${openMarker}`);
  return source.slice(start + openMarker.length, end);
}

const toolsBlock = declaration("export const TOOLS: ToolDef[] = [", "\n];");
const aliasesBlock = declaration(
  "export const TOOL_ALIASES: Record<string, string> = {",
  "\n};"
);

/** Names actually registered in TOOLS (what tools/list advertises). */
const registered = new Set<string>();
for (const m of toolsBlock.matchAll(/^\s*name:\s*"([^"]+)",\s*$/gm)) {
  if (m[1]) registered.add(m[1]);
}

/** Dotted legacy name -> canonical name entries in TOOL_ALIASES. */
const aliases: Array<{ dotted: string; canonical: string }> = [];
for (const m of aliasesBlock.matchAll(/^\s*"([^"]+)":\s*"([^"]+)",\s*$/gm)) {
  if (m[1] && m[2]) aliases.push({ dotted: m[1], canonical: m[2] });
}

const DOTTED = /^ruview\.[a-z0-9_]+\.[a-z0-9_]+$/;
const CANONICAL = /^ruview_[a-z0-9_]+$/;

describe("TOOL_ALIASES offline resolution contract", () => {
  it("maps every legacy dotted alias to a registered ruview_* tool, with no orphaned aliases", () => {
    expect(aliases.length).toBeGreaterThan(0);

    const malformedKeys = aliases
      .filter(({ dotted }) => !DOTTED.test(dotted))
      .map(({ dotted }) => dotted);
    expect(malformedKeys).toEqual([]); // legacy dotted form only

    const malformedTargets = aliases
      .filter(({ canonical }) => !CANONICAL.test(canonical))
      .map(({ canonical }) => canonical);
    expect(malformedTargets).toEqual([]); // canonical underscore form only

    const duplicateKeys = aliases
      .map(({ dotted }) => dotted)
      .filter((dotted, i, all) => all.indexOf(dotted) !== i);
    expect(duplicateKeys).toEqual([]); // duplicate keys make lookup ambiguous

    const orphans = aliases
      .filter(({ canonical }) => !registered.has(canonical))
      .map(({ dotted, canonical }) => `${dotted} -> ${canonical}`);
    expect(orphans).toEqual([]); // every alias must resolve to a registered tool

    // Router-only: dots never leak into tools/list, so aliases are the sole
    // path for pre-ADR-264 names — keep advertised names canonical too.
    const advertisedDotted = [...registered].filter((name) =>
      name.includes(".")
    );
    expect(advertisedDotted).toEqual([]);
  });
});
