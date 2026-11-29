/**
 * ADR-264 O4/O5 offline tool-definition contract test.
 *
 * This suite reads the tool registry source as text instead of importing
 * index.ts: it therefore runs with no sensing server, no cog binary, and no
 * MCP transport. It guards the invariants that make input validation work:
 *
 *   1. Every advertised tool has a canonical `ruview_<snake_case>` name.
 *   2. Every advertised tool declares BOTH a Zod `schema` (the single
 *      validation source) and a `handler` — a tool missing `schema` would be
 *      registered without input validation at the CallTool gate.
 *   3. Names are unique (a duplicate would make the alias lookup ambiguous).
 *   4. Legacy dotted names live only in TOOL_ALIASES and every alias resolves
 *      to a registered canonical tool (tools/list advertises underscores only).
 *
 * Keeping this as pure text/AST-style inspection means the contract can be
 * audited without compiling the package or loading the MCP SDK.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const indexPath = resolve(process.cwd(), "src/index.ts");
const source = readFileSync(indexPath, "utf-8");

/** Extract a named top-level declaration block by its opening line. */
function block(startMarker: string, endMarker: string): string {
  const start = source.indexOf(startMarker);
  if (start === -1) throw new Error(`Missing declaration: ${startMarker}`);
  const end = source.indexOf(endMarker, start);
  if (end === -1) throw new Error(`Unterminated declaration: ${startMarker}`);
  return source.slice(start + startMarker.length, end);
}

const toolsBlock = block(
  "export const TOOLS: ToolDef[] = [",
  "\n];"
);
const aliasesBlock = block(
  "export const TOOL_ALIASES: Record<string, string> = {",
  "\n};"
);

/** Canonical tool names advertised by tools/list. */
const advertisedNames: string[] = [];
for (const match of toolsBlock.matchAll(/^\s*name:\s*"([^"]+)",\s*$/gm)) {
  advertisedNames.push(match[1] as string);
}

/** Validation-source and handler declarations (one of each per tool). */
const schemaCount = (toolsBlock.match(/^\s*schema:\s*\S+,?\s*$/gm) ?? []).length;
const handlerCount = (toolsBlock.match(/^\s*handler:\s*/gm) ?? []).length;

/** Deprecation-cycle aliases: dotted name -> canonical name. */
const aliases = new Map<string, string>();
for (const match of aliasesBlock.matchAll(/^\s*"([^"]+)":\s*"([^"]+)",\s*$/gm)) {
  aliases.set(match[1] as string, match[2] as string);
}

describe("TOOLS registry contract (ADR-264 O4/O5)", () => {
  it("advertises at least one tool", () => {
    expect(advertisedNames.length).toBeGreaterThan(0);
  });

  it("uses canonical underscore-form names only (no dotted names in tools/list)", () => {
    expect(advertisedNames.length).toBeGreaterThan(0);
    for (const name of advertisedNames) {
      expect(name).toMatch(/^ruview_[a-z0-9_]+$/);
    }
  });

  it("has unique tool names", () => {
    expect(new Set(advertisedNames).size).toBe(advertisedNames.length);
  });

  it("declares a Zod schema and a handler for every tool", () => {
    // Both counts must match the number of tools: a tool without `schema`
    // would bypass the single CallTool validation gate (ADR-264 O5).
    expect(schemaCount).toBe(advertisedNames.length);
    expect(handlerCount).toBe(advertisedNames.length);
  });

  it("resolves every legacy dotted alias to a registered canonical tool", () => {
    expect(aliases.size).toBeGreaterThan(0);
    for (const [dotted, canonical] of aliases) {
      expect(dotted).toMatch(/^ruview\.[a-z_]+\.[a-z_]+$/);
      expect(advertisedNames).toContain(canonical);
    }
  });
});
