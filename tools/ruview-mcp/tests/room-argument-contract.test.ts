/**
 * ADR-264 O5 offline *focused* input-normalization contract for a SECOND
 * sensing tool: `ruview_bfld_last_scan`.
 *
 * Where presence-input-normalization-contract.test.ts pins `node_id` on
 * `ruview_presence_now`, this suite pins the sibling tool's `room` argument:
 * it must be REQUIRED (an omitted room is rejected at the single CallTool
 * gate) and NON-BLANK (empty / whitespace-only values are rejected after
 * trimming). A blank room would otherwise collapse distinct rooms onto one
 * unnamed BFLD scan.
 *
 * No MCP SDK, no `zod` import, no compile step, no sensing server. The test
 * reads the committed `src/index.ts` as text to find the tool's registry entry
 * and its `schema:` symbol, resolves that symbol through the index's own
 * imports, and reads the schema declaration as text. From the declared Zod
 * chain it derives a tiny pure-JS predicate (`z.string()` / `.trim()` /
 * `.min(n)` / `.optional()`) and asserts the behavior against concrete inputs.
 *
 * A mutation check is built in: each guard bit is flipped in memory and the
 * predicate is shown to flip with it, so the assertions cannot pass on a
 * vacuous/mis-parsed chain.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const TOOL_NAME = "ruview_bfld_last_scan";
const FIELD = "room";

/** Text between matching brackets, skipping quoted strings and comments. */
function balanced(source: string, openIndex: number, open: string, close: string): string {
  let depth = 0;
  for (let i = openIndex; i < source.length; i++) {
    const ch = source[i];
    if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < source.length && source[i] !== quote) {
        if (source[i] === "\\") i++;
        i++;
      }
      continue;
    }
    if (ch === "/" && source[i + 1] === "/") {
      while (i < source.length && source[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && source[i + 1] === "*") {
      const end = source.indexOf("*/", i + 2);
      i = end === -1 ? source.length : end + 1;
      continue;
    }
    if (ch === open) depth++;
    else if (ch === close) {
      depth--;
      if (depth === 0) return source.slice(openIndex + 1, i);
    }
  }
  throw new Error(`Unbalanced ${open}${close}`);
}

/** The `room: z.string()....` chain for one shallow field of a z.object. */
function fieldChain(objectBody: string, key: string): string {
  const lines = objectBody.split("\n");
  const fields: Array<{ key: string; indent: number; index: number }> = [];
  lines.forEach((line, index) => {
    const m = /^(\s*)([A-Za-z_$][\w$]*)\s*:\s*/.exec(line);
    if (m) fields.push({ key: m[2] as string, indent: (m[1] ?? "").length, index });
  });
  const shallowIndent = Math.min(...fields.map((f) => f.indent));
  const shallow = fields.filter((f) => f.indent === shallowIndent);
  const at = shallow.findIndex((f) => f.key === key);
  if (at === -1) throw new Error(`No shallow field '${key}' in schema body`);
  const end = shallow[at + 1]?.index ?? lines.length;
  return lines.slice(shallow[at]!.index, end).join("\n");
}

interface Guard {
  isString: boolean;
  trim: boolean;
  min: number | null;
  optional: boolean;
}

/** Derive the declared normalization from the Zod chain text alone. */
function guardOf(chain: string): Guard {
  const minMatch = /\.min\s*\(\s*(\d+)\s*\)/.exec(chain);
  return {
    // Allow the `z` and `.string()` to sit on separate lines.
    isString: /\bz\s*\.\s*string\s*\(\s*\)/.test(chain),
    trim: /\.trim\s*\(\s*\)/.test(chain),
    min: minMatch ? Number(minMatch[1]) : null,
    optional: /\.optional\s*\(\s*\)/.test(chain),
  };
}

/** Pure-JS evaluation of the declared chain — dependency-free. */
function accepts(guard: Guard, value: unknown): boolean {
  if (value === undefined) return guard.optional;
  if (typeof value !== "string" || !guard.isString) return false;
  const normalized = guard.trim ? value.trim() : value;
  if (guard.min !== null && normalized.length < guard.min) return false;
  return true;
}

// ── Resolve the tool + its declared schema from committed text ─────────────

const indexSource = readFileSync(resolve(process.cwd(), "src/index.ts"), "utf-8");

const toolMarker = `name: "${TOOL_NAME}",`;
const toolAt = indexSource.indexOf(toolMarker);
if (toolAt === -1) throw new Error(`src/index.ts does not register ${TOOL_NAME}`);
const toolBlock = indexSource.slice(toolAt, toolAt + 1600);

const schemaMatch = /schema:\s*([A-Za-z_$][\w$]*)\s*,/.exec(toolBlock);
if (!schemaMatch) throw new Error(`${TOOL_NAME} has no 'schema:' declaration`);
const schemaSymbol = schemaMatch[1] as string;

// Resolve <symbol> -> ./tools/<file>.js via the index's own import statements.
let schemaRel: string | undefined;
for (const m of indexSource.matchAll(
  /import\s+(?:type\s+)?\{([^}]*)\}\s*from\s*"([^"]+)"/g
)) {
  const names = (m[1] as string)
    .split(",")
    .map((part) => part.trim().split(/\s+as\s+/).pop()?.trim());
  if (names.includes(schemaSymbol)) schemaRel = m[2] as string;
}
if (!schemaRel?.startsWith("./tools/")) {
  throw new Error(`No ./tools import found for schema ${schemaSymbol}`);
}

const schemaPath = resolve(
  process.cwd(),
  "src",
  schemaRel.replace(/^\.\//, "").replace(/\.js$/, ".ts")
);
const schemaSource = readFileSync(schemaPath, "utf-8");

const declAt = schemaSource.indexOf(`export const ${schemaSymbol} `);
if (declAt === -1) throw new Error(`No 'export const ${schemaSymbol}' declaration`);
const zObjectAt = schemaSource.indexOf("z.object", declAt);
if (zObjectAt === -1 || zObjectAt > declAt + 200) {
  throw new Error(`${schemaSymbol} is not a z.object(...) schema`);
}
const braceAt = schemaSource.indexOf("{", zObjectAt);
const schemaBody = balanced(schemaSource, braceAt, "{", "}");

const roomChain = fieldChain(schemaBody, FIELD);
const guard = guardOf(roomChain);

// ── Contract assertions (plain Jest globals; no SDK, no import of zod) ─────

describe(`${TOOL_NAME}.${FIELD} input normalization (offline, text-only)`, () => {
  it("resolves the second sensing tool to a declared z.object schema with a room field", () => {
    expect(TOOL_NAME).toMatch(/^ruview_[a-z0-9_]+$/);
    expect(TOOL_NAME).not.toBe("ruview_presence_now"); // the FIRST tool's contract
    expect(schemaSymbol).toMatch(/^[A-Za-z_$][\w$]*$/);
    expect(schemaSource).toContain(`export const ${schemaSymbol} `);
    expect(schemaBody.length).toBeGreaterThan(0);
    expect(roomChain).toContain(FIELD);
    expect(guard.isString).toBe(true);
  });

  it("requires room (omission is rejected, not defaulted)", () => {
    // Non-vacuous: the guard must be read from an explicit string chain.
    expect(guard.isString).toBe(true);
    expect(guard.optional).toBe(false);

    expect(accepts(guard, undefined)).toBe(false);
    expect(accepts(guard, "living_room")).toBe(true);
  });

  it("rejects empty and whitespace-only rooms", () => {
    // Non-vacuous: both bits must come from explicit chain modifiers.
    expect(guard.trim).toBe(true);
    expect(guard.min).not.toBeNull();
    expect(guard.min as number).toBeGreaterThanOrEqual(1);

    expect(accepts(guard, "")).toBe(false);
    expect(accepts(guard, "   ")).toBe(false);
    expect(accepts(guard, "\t\n")).toBe(false);
    expect(accepts(guard, " living_room ")).toBe(true); // trimmed, then non-empty
  });

  it("mutation check: flipping each guard bit flips the predicate", () => {
    // Required: making the field optional would let omission through.
    expect(accepts({ ...guard, optional: true }, undefined)).toBe(true);
    expect(accepts(guard, undefined)).toBe(false);

    // Non-blank: dropping .min(1) would let "" through.
    expect(guard.min).toBe(1);
    expect(accepts({ ...guard, min: null }, "")).toBe(true);
    expect(accepts(guard, "")).toBe(false);

    // Trim: without .trim(), whitespace-only would satisfy min(1).
    expect(accepts({ ...guard, trim: false }, "   ")).toBe(true);
    expect(accepts(guard, "   ")).toBe(false);
  });
});
