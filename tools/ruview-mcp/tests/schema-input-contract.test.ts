/**
 * ADR-264 O5 offline schema-input contract (no MCP SDK / sensing server).
 *
 * Reads `src/index.ts` as text to enumerate the registered `ruview_*` tools
 * and the schema symbols they declare. Each symbol is then resolved to its
 * declaration file *through the index's own import statements* and read as
 * text too — no application module is imported, no SDK is installed, nothing
 * is compiled, and no sensing server / cog binary is contacted.
 *
 * Guards two invariants that keep the single CallTool validation gate honest:
 *
 *   1. Every advertised tool's Zod object declares at least one input
 *      property, or is explicitly documented as taking no arguments (an
 *      empty `z.object({})` is only legitimate when intentional).
 *   2. No schema declares contradictory required/optional intent: duplicate
 *      keys, `.optional()` + `.nonoptional()` on one field, an `.optional()`
 *      field re-required by `.required(...)`, or a required field silently
 *      made optional by a whole-object `.partial()`.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const indexPath = resolve(process.cwd(), "src/index.ts");
const indexSource = readFileSync(indexPath, "utf-8");

/** Slice a top-level declaration by its opening/closing lines. */
function declaration(source: string, openMarker: string, closeMarker: string): string {
  const start = source.indexOf(openMarker);
  if (start === -1) throw new Error(`Missing declaration: ${openMarker}`);
  const end = source.indexOf(closeMarker, start + openMarker.length);
  if (end === -1) throw new Error(`Unterminated declaration: ${openMarker}`);
  return source.slice(start + openMarker.length, end);
}

/**
 * Advance past a comment starting at `i`. Returns -1 when `i` is not a
 * comment opener; otherwise the index of the last comment character (the
 * enclosing for-loop's increment then lands on the following code).
 */
function skipComment(source: string, i: number): number {
  if (source[i] === "/" && source[i + 1] === "/") {
    let j = i + 2;
    while (j < source.length && source[j] !== "\n") j++;
    return j - 1;
  }
  if (source[i] === "/" && source[i + 1] === "*") {
    let j = i + 2;
    while (j < source.length && !(source[j] === "*" && source[j + 1] === "/")) j++;
    return Math.min(j + 1, source.length - 1);
  }
  return -1;
}

/** Index of the first `;` outside a string literal or comment. */
function statementEnd(source: string, from: number): number {
  for (let i = from; i < source.length; i++) {
    const commentEnd = skipComment(source, i);
    if (commentEnd !== -1) {
      i = commentEnd;
      continue;
    }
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
    if (ch === ";") return i;
  }
  throw new Error("Unterminated statement");
}

/** Text between matching brackets, skipping quoted strings. */
function balanced(source: string, openIndex: number, open: string, close: string): string {
  let depth = 0;
  for (let i = openIndex; i < source.length; i++) {
    const commentEnd = skipComment(source, i);
    if (commentEnd !== -1) {
      i = commentEnd;
      continue;
    }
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
    if (ch === open) depth++;
    else if (ch === close) {
      depth--;
      if (depth === 0) return source.slice(openIndex + 1, i);
    }
  }
  throw new Error(`Unbalanced ${open}${close}`);
}

/** Explicit "this tool takes no arguments" documentation marker. */
const NO_ARG_DOC =
  /no[- ]?args?\b|takes no (arguments?|parameters?|input)|without arguments|zero[- ]arg|no input (properties|parameters|arguments)/i;

interface ToolEntry {
  name: string;
  schemaSymbol: string;
  doc: string;
}

interface SchemaField {
  key: string;
  chain: string;
}

interface ParsedSchema {
  fields: SchemaField[];
  requiredList: string[];
  requireAll: boolean;
  partial: boolean;
  doc: string;
}

// ── Parse the registry from src/index.ts (text only) ────────────────────────

const toolsBlock = declaration(indexSource, "export const TOOLS: ToolDef[] = [", "\n];");

const tools: ToolEntry[] = [];
for (const m of toolsBlock.matchAll(/^\s*name:\s*"([^"]+)",\s*$/gm)) {
  const name = m[1] as string;
  const rest = toolsBlock.slice((m.index ?? 0) + m[0].length);
  const sm = /^\s*schema:\s*([A-Za-z_$][\w$]*)\s*,?\s*$/m.exec(rest);
  if (!sm) throw new Error(`Tool ${name} has no 'schema:' declaration`);
  tools.push({ name, schemaSymbol: sm[1] as string, doc: rest.slice(0, sm.index ?? 0) });
}

/** Schema symbol -> relative source path, taken from the index's imports. */
const schemaPaths = new Map<string, string>();
for (const m of indexSource.matchAll(/import\s+(?:type\s+)?\{([^}]*)\}\s*from\s*"([^"]+)"/g)) {
  const modulePath = m[2] as string;
  if (!modulePath.startsWith("./tools/")) continue;
  for (const raw of (m[1] as string).split(",")) {
    const symbol = raw.trim().split(/\s+as\s+/).pop()?.trim();
    if (symbol) schemaPaths.set(symbol, modulePath);
  }
}

/** Parse one `export const <symbol> = z.object({ ... })` declaration as text. */
function parseSchema(text: string, symbol: string): ParsedSchema {
  const declStart = text.indexOf(`export const ${symbol} `);
  if (declStart === -1) throw new Error(`No 'export const ${symbol}' in schema source`);
  const declEnd = statementEnd(text, declStart);
  const decl = text.slice(declStart, declEnd);

  const objMatch = /z\.object\s*\(\s*\{/.exec(decl);
  if (!objMatch) throw new Error(`${symbol} is not a z.object(...) schema`);
  const braceStart = decl.indexOf("{", objMatch.index ?? 0);
  const body = balanced(decl, braceStart, "{", "}");
  const afterObject = decl.slice(braceStart + body.length + 2);

  // Field keys are the shallowest `key: ...` lines in the object body.
  const lines = body.split("\n");
  const candidates: Array<{ indent: number; index: number; key: string; rest: string }> = [];
  lines.forEach((line, index) => {
    const fm = /^(\s*)([A-Za-z_$][\w$]*)\s*:\s*(.*)$/.exec(line);
    if (fm) {
      candidates.push({
        indent: (fm[1] ?? "").length,
        index,
        key: fm[2] as string,
        rest: fm[3] ?? "",
      });
    }
  });
  const fieldIndent = candidates.length
    ? Math.min(...candidates.map((c) => c.indent))
    : 0;

  const fields: SchemaField[] = [];
  const shallow = candidates.filter((c) => c.indent === fieldIndent);
  for (let i = 0; i < shallow.length; i++) {
    const c = shallow[i] as (typeof shallow)[number];
    const next = shallow[i + 1];
    const end = next ? next.index : lines.length;
    fields.push({
      key: c.key,
      chain: [c.rest, ...lines.slice(c.index + 1, end)].join("\n"),
    });
  }

  // Whole-object required/optional transforms applied after z.object({...}).
  const requiredList: string[] = [];
  for (const m of afterObject.matchAll(/\.required\s*\(\s*\{([^}]*)\}/g)) {
    for (const f of (m[1] as string).matchAll(/([A-Za-z_$][\w$]*)\s*:/g)) {
      if (f[1]) requiredList.push(f[1]);
    }
  }
  const requireAll = /\.required\s*\(\s*\)/.test(afterObject);
  const partial = /\.partial\s*\(\s*\)/.test(afterObject);

  // Comments immediately above the declaration plus the declaration itself.
  const doc = text.slice(Math.max(0, declStart - 800), declStart) + decl;
  return { fields, requiredList, requireAll, partial, doc };
}

const parsedSchemas = new Map<string, ParsedSchema>();
for (const tool of tools) {
  if (parsedSchemas.has(tool.schemaSymbol)) continue;
  const rel = schemaPaths.get(tool.schemaSymbol);
  if (!rel) throw new Error(`No ./tools import found for schema ${tool.schemaSymbol}`);
  const sourcePath = resolve(
    process.cwd(),
    "src",
    (rel as string).replace(/^\.\//, "").replace(/\.js$/, ".ts")
  );
  parsedSchemas.set(
    tool.schemaSymbol,
    parseSchema(readFileSync(sourcePath, "utf-8"), tool.schemaSymbol)
  );
}

// ── Contract assertions ────────────────────────────────────────────────────

describe("ruview_* schema input contract (offline, text-only)", () => {
  it("resolves every registered tool to a declared z.object schema", () => {
    expect(tools.length).toBeGreaterThan(0);
    for (const tool of tools) {
      expect(tool.name).toMatch(/^ruview_[a-z0-9_]+$/);
      expect(parsedSchemas.has(tool.schemaSymbol)).toBe(true);
    }
    // Non-vacuous: at least one real input property was discovered.
    const total = [...parsedSchemas.values()].reduce((n, s) => n + s.fields.length, 0);
    expect(total).toBeGreaterThan(0);
  });

  it("gives every tool an input property or explicit no-arg documentation", () => {
    const undocumented: string[] = [];
    for (const tool of tools) {
      const schema = parsedSchemas.get(tool.schemaSymbol) as ParsedSchema;
      if (schema.fields.length === 0) {
        const evidence = `${tool.doc}\n${schema.doc}`;
        if (!NO_ARG_DOC.test(evidence)) undocumented.push(tool.name);
      }
    }
    expect(undocumented).toEqual([]);
  });

  it("declares no contradictory required/optional fields", () => {
    const contradictions: string[] = [];
    for (const tool of tools) {
      const schema = parsedSchemas.get(tool.schemaSymbol) as ParsedSchema;
      const seen = new Set<string>();
      for (const field of schema.fields) {
        if (seen.has(field.key)) {
          contradictions.push(`${tool.name}: duplicate field '${field.key}'`);
        }
        seen.add(field.key);

        const optional = /\.optional\s*\(\s*\)/.test(field.chain);
        const nonOptional = /\.nonoptional\s*\(\s*\)/.test(field.chain);
        const hasDefault = /\.default\s*\(/.test(field.chain);
        const required = !optional && !nonOptional && !hasDefault;

        if (optional && nonOptional) {
          contradictions.push(`${tool.name}.${field.key}: both .optional() and .nonoptional()`);
        }
        if (optional && (schema.requireAll || schema.requiredList.includes(field.key))) {
          contradictions.push(`${tool.name}.${field.key}: .optional() but re-required by .required()`);
        }
        if (required && schema.partial) {
          contradictions.push(`${tool.name}.${field.key}: required field made optional by .partial()`);
        }
      }
    }
    expect(contradictions).toEqual([]);
  });
});
