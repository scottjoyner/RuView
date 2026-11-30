/**
 * ADR-264 O5 offline *focused* input contract: is `room` required on
 * `ruview_presence_now`?
 *
 * The sibling sensing tool `ruview_bfld_last_scan` now declares
 * `room: z.string().trim().min(1)` (required, non-blank — see
 * room-argument-contract.test.ts). This suite checks the COMMITTED schema for
 * `ruview_presence_now` rather than assuming parity: `presenceNowSchema`
 * declares no `room` field at all, only optional `node_id` and
 * `sensing_server_url`. Room is therefore optional by design for this tool,
 * and a no-arg / no-room call must be accepted at the single CallTool gate.
 *
 * No MCP SDK, no `zod` import, no compile step, no sensing server. The test
 * reads the committed `src/index.ts` and the resolved schema file as text,
 * derives a tiny pure-JS predicate, and asserts with plain Jest globals. A
 * built-in mutation check injects bfld's required non-blank room guard and
 * shows the no-room call then fails, so the assertion is not vacuous.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const TOOL_NAME = "ruview_presence_now";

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

/** Shallow `key: z....` chains of a z.object body, keyed by field name. */
function shallowFields(objectBody: string): Record<string, string> {
  const lines = objectBody.split("\n");
  const fields: Array<{ key: string; indent: number; index: number }> = [];
  lines.forEach((line, index) => {
    const trimmed = line.trim();
    if (trimmed.startsWith("*") || trimmed.startsWith("//") || trimmed.startsWith("/*")) return;
    const m = /^(\s*)([A-Za-z_$][\w$]*)\s*:\s*/.exec(line);
    if (m) fields.push({ key: m[2] as string, indent: (m[1] ?? "").length, index });
  });
  if (fields.length === 0) throw new Error("No shallow fields in schema body");
  const shallowIndent = Math.min(...fields.map((f) => f.indent));
  const shallow = fields.filter((f) => f.indent === shallowIndent);
  const chains: Record<string, string> = {};
  shallow.forEach((f, i) => {
    const end = shallow[i + 1]?.index ?? lines.length;
    chains[f.key] = lines.slice(f.index, end).join("\n");
  });
  return chains;
}

interface Guard {
  isString: boolean;
  trim: boolean;
  min: number | null;
  optional: boolean;
}

/** Derive the declared normalization from a Zod chain's text alone. */
function guardOf(chain: string): Guard {
  const minMatch = /\.min\s*\(\s*(\d+)\s*\)/.exec(chain);
  return {
    isString: /\bz\s*\.\s*string\s*\(\s*\)/.test(chain),
    trim: /\.trim\s*\(\s*\)/.test(chain),
    min: minMatch ? Number(minMatch[1]) : null,
    optional: /\.optional\s*\(\s*\)/.test(chain),
  };
}

/** Pure-JS evaluation of one declared field guard — dependency-free. */
function acceptsField(guard: Guard, value: unknown): boolean {
  if (value === undefined) return guard.optional;
  if (typeof value !== "string" || !guard.isString) return false;
  const normalized = guard.trim ? value.trim() : value;
  if (guard.min !== null && normalized.length < guard.min) return false;
  return true;
}

/** Pure-JS evaluation of a whole input object against the declared fields. */
function acceptsInput(guards: Record<string, Guard>, input: Record<string, unknown>): boolean {
  for (const [key, guard] of Object.entries(guards)) {
    if (!acceptsField(guard, input[key])) return false;
  }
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

const fieldChains = shallowFields(schemaBody);
const guards: Record<string, Guard> = {};
for (const [key, chain] of Object.entries(fieldChains)) guards[key] = guardOf(chain);

// ── Contract assertions (plain Jest globals; no SDK, no import of zod) ─────

describe(`${TOOL_NAME} room optionality (offline, text-only)`, () => {
  it("resolves the registered tool to its declared z.object schema", () => {
    expect(TOOL_NAME).toBe("ruview_presence_now");
    expect(schemaSymbol).toMatch(/^[A-Za-z_$][\w$]*$/);
    expect(schemaSource).toContain(`export const ${schemaSymbol} `);
    expect(schemaBody.length).toBeGreaterThan(0);
    expect(Object.keys(guards)).toContain("node_id");
    expect(guards["node_id"]!.isString).toBe(true);
  });

  it("does not require room: a no-arg / no-room call is valid", () => {
    // Committed presenceNowSchema has no `room` field (bfld's sibling does).
    // Pin that optionality explicitly instead of assuming tool parity.
    const roomGuard = guards["room"];
    expect(roomGuard === undefined || roomGuard.optional).toBe(true);
    expect(Object.values(guards).every((g) => g.optional)).toBe(true);

    expect(acceptsInput(guards, {})).toBe(true);
    expect(acceptsInput(guards, { node_id: "node-1" })).toBe(true);
  });

  it("mutation check: adding bfld's required non-blank room breaks the no-room call", () => {
    const withRequiredRoom: Record<string, Guard> = {
      ...guards,
      room: { isString: true, trim: true, min: 1, optional: false },
    };
    expect(acceptsInput(guards, {})).toBe(true); // committed schema
    expect(acceptsInput(withRequiredRoom, {})).toBe(false); // mutated: omitted
    expect(acceptsInput(withRequiredRoom, { room: "  " })).toBe(false); // mutated: blank
    expect(acceptsInput(withRequiredRoom, { room: "living_room" })).toBe(true);

    // Predicate is non-vacuous for existing fields too: making node_id
    // required must reject the same empty input.
    const requiredNode: Record<string, Guard> = {
      ...guards,
      node_id: { ...guards["node_id"]!, optional: false },
    };
    expect(acceptsInput(requiredNode, {})).toBe(false);
  });
});
