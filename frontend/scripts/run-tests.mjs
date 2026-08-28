/**
 * Numora — Node-only test runner.
 *
 * Executes the vitest-style suites in `src/engine/**\/__tests__/*.test.ts`
 * using Node's built-in TypeScript type-stripping, with two module hooks:
 *
 *   1. extensionless relative imports  ->  `.ts` / `/index.ts`
 *   2. bare `vitest`                   ->  ./vitest-shim.mjs
 *
 * This exists because the analytic suite must be runnable without installing
 * dependencies. `npx vitest run` runs the same files unchanged.
 *
 *   node scripts/run-tests.mjs [filter]
 */

import { registerHooks } from 'node:module';
import { existsSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join, resolve } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const SHIM = pathToFileURL(join(HERE, 'vitest-shim.mjs')).href;
const SRC = resolve(HERE, '..', 'src');

registerHooks({
  resolve(spec, ctx, next) {
    if (spec === 'vitest') return next(SHIM, ctx);
    if ((spec.startsWith('./') || spec.startsWith('../')) && !/\.[a-z0-9]+$/i.test(spec)) {
      const base = ctx.parentURL ? new URL(spec, ctx.parentURL) : null;
      if (base) {
        for (const ext of ['.ts', '.tsx', '/index.ts']) {
          if (existsSync(fileURLToPath(new URL(base.href + ext)))) {
            return next(base.href + ext, ctx);
          }
        }
      }
    }
    return next(spec, ctx);
  },
});

function walk(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) walk(full, out);
    else if (/\.test\.ts$/.test(name)) out.push(full);
  }
  return out;
}

const filter = process.argv[2] ?? '';
const files = walk(SRC).filter((f) => f.includes(filter)).sort();

const shim = await import(SHIM);

let passed = 0;
let failed = 0;
const failures = [];

for (const file of files) {
  shim.state.suites.length = 0;
  shim.state.hooks.beforeEach.length = 0;
  shim.state.hooks.afterEach.length = 0;

  try {
    await import(pathToFileURL(file).href);
  } catch (err) {
    failed++;
    failures.push({ name: `${file} (import)`, err });
    console.log(`\x1b[31m✗\x1b[0m ${file.replace(SRC, 'src')} — failed to import`);
    console.log(`    ${err?.stack?.split('\n').slice(0, 4).join('\n    ')}`);
    continue;
  }

  console.log(`\n\x1b[2m${file.replace(SRC, 'src')}\x1b[0m`);
  for (const suite of shim.state.suites) {
    for (const t of suite.tests) {
      const label = `${suite.name} › ${t.name}`;
      try {
        for (const h of shim.state.hooks.beforeEach) await h();
        await t.fn();
        for (const h of shim.state.hooks.afterEach) await h();
        passed++;
        console.log(`  \x1b[32m✓\x1b[0m ${label}`);
      } catch (err) {
        failed++;
        failures.push({ name: label, err });
        console.log(`  \x1b[31m✗\x1b[0m ${label}`);
        console.log(`      \x1b[31m${err?.message ?? err}\x1b[0m`);
      }
    }
  }
}

console.log(
  `\n${failed === 0 ? '\x1b[32m' : '\x1b[31m'}${passed} passed, ${failed} failed\x1b[0m` +
  ` (${files.length} file${files.length === 1 ? '' : 's'})`
);

if (failed > 0) {
  console.log('\n\x1b[31mFailures:\x1b[0m');
  for (const f of failures) console.log(`  • ${f.name}\n      ${f.err?.message ?? f.err}`);
}

process.exit(failed === 0 ? 0 : 1);
