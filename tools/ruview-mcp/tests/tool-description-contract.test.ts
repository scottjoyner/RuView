/**
 * Offline advertised-tool DESCRIPTION contract (ADR-264).
 *
 * Reads the committed src/index.ts as text — no imports from src, no MCP SDK,
 * no Zod, no sensing server, no build step. `tools/list` sends each TOOLS
 * entry's `description` verbatim to the calling agent, so every advertised
 * `ruview_*` tool must carry a non-empty, non-whitespace description; an empty
 * one leaves callers with no usable tool documentation.
 *
 * Assertions use only Node's built-in `node:assert/strict` (dependency-free);
 * Jest supplies only `describe`/`it` so this runs with the existing suite.
 *
 * A built-in mutation check blanks a committed description in memory and shows
 * the checker then fails, so the assertions cannot pass vacuously.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const source = readFileSync(resolve(process.cwd(), "src/index.ts"), "utf-8");
const OPEN = "export const TOOLS: ToolDef[] = [";
// Fresh regex per use: `exec` advances `lastIndex` on a shared global regex,
// which would make later matchAll() calls silently skip leading tools.
const namePattern = () => /^\s*name:\s*"([^"]+)"\s*,?\s*$/gm;

/** Slice a top-level declaration by its opening and closing markers. */
function toolsBlockOf(src: string): string {
  const start = src.indexOf(OPEN);
  assert.notEqual(start, -1, "missing TOOLS declaration in src/index.ts");
  const blockStart = start + OPEN.length;
  const end = src.indexOf("\n];", blockStart);
  assert.notEqual(end, -1, "unterminated TOOLS declaration");
  return src.slice(blockStart, end);
}

interface ToolDoc {
  name: string;
  /** The `+`-concatenated description literals, joined and trimmed. */
  description: string;
}

/** Decode the simple escapes a description literal may contain. */
function decodeLiteral(part: string): string {
  return part
    .replace(/\\n/g, "\n")
    .replace(/\\t/g, "\t")
    .replace(/\\r/g, "\r")
    .replace(/\\"/g, '"')
    .replace(/\\\\/g, "\\");
}

/**
 * Pure text parser: for every advertised `ruview_*` tool, read the
 * `description:` value up to the following `schema:` field and join its
 * double-quoted string literals. No eval, no imports, no SDK.
 */
function advertisedDocs(src: string): ToolDoc[] {
  const block = toolsBlockOf(src);
  const names = Array.from(block.matchAll(namePattern()), (m) => ({
    name: m[1] as string,
    start: m.index ?? 0,
    end: (m.index ?? 0) + m[0].length,
  }));
  assert.ok(names.length > 0, "expected at least one advertised tool");

  return names.map((entry, i) => {
    const nextStart = i + 1 < names.length ? names[i + 1]!.start : block.length;
    const slice = block.slice(entry.end, nextStart);

    const dIdx = slice.indexOf("description:");
    assert.notEqual(dIdx, -1, `tool ${entry.name} has no description field`);
    const valueStart = dIdx + "description:".length;
    const schemaIdx = slice.indexOf("schema:", valueStart);
    assert.notEqual(
      schemaIdx,
      -1,
      `tool ${entry.name}: description has no following schema:`
    );

    const parts: string[] = [];
    for (const m of slice
      .slice(valueStart, schemaIdx)
      .matchAll(/"((?:[^"\\]|\\.)*)"/g)) {
      if (m[1] !== undefined) parts.push(decodeLiteral(m[1]));
    }
    return { name: entry.name, description: parts.join("").trim() };
  });
}

/** Replace the first tool's description value with a blank literal. */
function withFirstDescriptionBlanked(src: string, replacement: string): string {
  const block = toolsBlockOf(src);
  const first = namePattern().exec(block);
  assert.ok(first, "expected an advertised tool to mutate");
  const dIdx = block.indexOf("description:", (first.index ?? 0) + first[0].length);
  assert.notEqual(dIdx, -1, "mutation anchor missing");
  const valueStart = dIdx + "description:".length;
  const schemaIdx = block.indexOf("schema:", valueStart);
  assert.notEqual(schemaIdx, -1, "mutation anchor unterminated");

  const mutatedBlock =
    block.slice(0, valueStart) +
    ` ${JSON.stringify(replacement)},` +
    block.slice(schemaIdx);
  const start = src.indexOf(OPEN);
  const blockStart = start + OPEN.length;
  const end = src.indexOf("\n];", blockStart);
  return src.slice(0, blockStart) + mutatedBlock + src.slice(end);
}

describe("advertised ruview_* tool descriptions are non-empty (offline)", () => {
  it("gives every advertised tool a non-empty description", () => {
    const docs = advertisedDocs(source);

    // The parser keys off the `ruview_` prefix; assert it did not silently
    // skip a tool whose name lacks that prefix (sibling name contract).
    const allNames = Array.from(toolsBlockOf(source).matchAll(namePattern()), (m) =>
      String(m[1])
    );
    assert.deepEqual(
      docs.map((doc) => doc.name),
      allNames,
      "every advertised tool must be ruview_* and have a parsed description"
    );

    const empty = docs.filter((doc) => doc.description.length === 0);
    assert.deepEqual(
      empty,
      [],
      "every advertised tool needs a non-empty description"
    );
    for (const { name, description } of docs) {
      assert.match(description, /[A-Za-z]/, `${name} description needs words`);
    }
  });

  it("mutation check: blanking a description makes the contract fail", () => {
    const committed = advertisedDocs(source);
    assert.equal(
      committed.filter((doc) => doc.description.length === 0).length,
      0,
      "committed source must pass the contract"
    );

    for (const replacement of ["", "   ", "\t\n"]) {
      const mutated = advertisedDocs(withFirstDescriptionBlanked(source, replacement));
      assert.equal(
        mutated.length,
        committed.length,
        "mutation must preserve the advertised tool count"
      );
      const empty = mutated.filter((doc) => doc.description.length === 0);
      assert.equal(
        empty.length,
        1,
        `mutation ${JSON.stringify(replacement)} must blank exactly one description`
      );
      assert.equal(empty[0]!.name, committed[0]!.name);
    }
  });
});
