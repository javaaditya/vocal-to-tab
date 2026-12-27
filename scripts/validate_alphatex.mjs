#!/usr/bin/env node
// Validate alphaTex files with the exact AlphaTab 1.9.0 importer.
// Usage: node scripts/validate_alphatex.mjs <file.tex> [more.tex ...]
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { importer, ImporterSettings } from "@coderline/alphatab";

const { AlphaTexImporter } = importer;

function formatLocation(d) {
  if (!d.start) return "";
  return ` (line ${d.start.line}, column ${d.start.column ?? d.start.col})`;
}

function formatError(error) {
  const lines = [error.message];
  const inner = error.cause ?? error;
  if (typeof inner.iterateDiagnostics === "function") {
    for (const d of inner.iterateDiagnostics()) {
      if (d.severity !== 2) continue;
      lines.push(`  ${d.code ? `[${d.code}] ` : ""}${d.message}${formatLocation(d)}`);
    }
  }
  return lines.join("\n");
}

function validate(path) {
  const tex = readFileSync(path, "utf-8");
  const imp = new AlphaTexImporter();
  imp.init(new ImporterSettings());
  imp.initFromString(tex);
  const score = imp.readScore();
  return score;
}

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("Usage: node scripts/validate_alphatex.mjs <file.tex> [more.tex ...]");
  process.exit(2);
}

let failures = 0;
for (const arg of args) {
  const path = resolve(arg);
  if (!existsSync(path)) {
    console.error(`${arg}: File not found: ${path}`);
    failures += 1;
    continue;
  }
  try {
    const score = validate(path);
    console.log(`${arg}: OK (${score.masterBars.length} bars, ${score.tracks.length} tracks)`);
  } catch (error) {
    console.error(`${arg}: ${formatError(error)}`);
    failures += 1;
  }
}

if (failures > 0) process.exit(1);
