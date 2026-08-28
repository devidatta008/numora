/**
 * Numora — zero-dependency `vitest` stand-in.
 *
 * The test suite under `src/engine/**\/__tests__` is written against the real
 * vitest API. This shim implements the subset that suite uses so the tests can
 * run with nothing but Node installed (`npm run test:node`). When the npm
 * registry is reachable, `npx vitest run` executes the exact same files.
 */

export const state = { suites: [], hooks: { beforeEach: [], afterEach: [] } };

let currentSuite = null;

export function describe(name, fn) {
  const parent = currentSuite;
  const suite = { name: parent ? `${parent.name} > ${name}` : name, tests: [] };
  state.suites.push(suite);
  currentSuite = suite;
  try {
    fn();
  } finally {
    currentSuite = parent;
  }
}

export function it(name, fn) {
  const suite = currentSuite ?? { name: '(root)', tests: [] };
  if (!currentSuite) state.suites.push(suite);
  suite.tests.push({ name, fn });
}

export const test = it;

export function beforeEach(fn) { state.hooks.beforeEach.push(fn); }
export function afterEach(fn) { state.hooks.afterEach.push(fn); }
export function beforeAll(fn) { state.hooks.beforeEach.push(fn); }
export function afterAll(fn) { state.hooks.afterEach.push(fn); }

// ─── Assertions ──────────────────────────────────────────────────────────────

function fmt(v) {
  if (typeof v === 'string') return JSON.stringify(v);
  if (typeof v === 'number' || typeof v === 'boolean' || v == null) return String(v);
  if (Array.isArray(v)) return `[${v.slice(0, 8).map(fmt).join(', ')}${v.length > 8 ? ', …' : ''}]`;
  try { return JSON.stringify(v).slice(0, 300); } catch { return String(v); }
}

function deepEqual(a, b) {
  if (a === b) return true;
  if (typeof a === 'number' && typeof b === 'number') {
    return Number.isNaN(a) && Number.isNaN(b);
  }
  if (a == null || b == null) return false;
  if (typeof a !== 'object' || typeof b !== 'object') return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  return ka.every((k) => deepEqual(a[k], b[k]));
}

function makeMatchers(actual, negated) {
  const ok = (pass, msg) => {
    if (negated ? pass : !pass) {
      throw new Error(negated ? `expected NOT ${msg}` : `expected ${msg}`);
    }
  };
  return {
    toBe: (e) => ok(Object.is(actual, e), `${fmt(actual)} to be ${fmt(e)}`),
    toEqual: (e) => ok(deepEqual(actual, e), `${fmt(actual)} to equal ${fmt(e)}`),
    toStrictEqual: (e) => ok(deepEqual(actual, e), `${fmt(actual)} to equal ${fmt(e)}`),
    toBeCloseTo: (e, digits = 2) => {
      const tol = Math.pow(10, -digits) / 2;
      ok(
        Number.isFinite(actual) && Number.isFinite(e) && Math.abs(actual - e) < tol,
        `${fmt(actual)} to be close to ${fmt(e)} (±${tol})`
      );
    },
    toBeGreaterThan: (e) => ok(actual > e, `${fmt(actual)} > ${fmt(e)}`),
    toBeGreaterThanOrEqual: (e) => ok(actual >= e, `${fmt(actual)} >= ${fmt(e)}`),
    toBeLessThan: (e) => ok(actual < e, `${fmt(actual)} < ${fmt(e)}`),
    toBeLessThanOrEqual: (e) => ok(actual <= e, `${fmt(actual)} <= ${fmt(e)}`),
    toBeNaN: () => ok(Number.isNaN(actual), `${fmt(actual)} to be NaN`),
    toBeTruthy: () => ok(!!actual, `${fmt(actual)} to be truthy`),
    toBeFalsy: () => ok(!actual, `${fmt(actual)} to be falsy`),
    toBeNull: () => ok(actual === null, `${fmt(actual)} to be null`),
    toBeUndefined: () => ok(actual === undefined, `${fmt(actual)} to be undefined`),
    toBeDefined: () => ok(actual !== undefined, `${fmt(actual)} to be defined`),
    toContain: (e) => ok(
      typeof actual === 'string' ? actual.includes(e) : Array.isArray(actual) && actual.includes(e),
      `${fmt(actual)} to contain ${fmt(e)}`
    ),
    toHaveLength: (e) => ok(actual?.length === e, `length ${fmt(actual?.length)} to be ${fmt(e)}`),
    toMatch: (re) => ok(
      typeof re === 'string' ? String(actual).includes(re) : re.test(String(actual)),
      `${fmt(actual)} to match ${re}`
    ),
    toThrow: (expected) => {
      let threw = false;
      let message = '';
      try { actual(); } catch (e) { threw = true; message = e?.message ?? String(e); }
      if (expected !== undefined && threw) {
        const matches = typeof expected === 'string'
          ? message.includes(expected)
          : expected.test(message);
        ok(matches, `thrown message ${fmt(message)} to match ${expected}`);
        return;
      }
      ok(threw, 'function to throw');
    },
  };
}

export function expect(actual) {
  const m = makeMatchers(actual, false);
  m.not = makeMatchers(actual, true);
  return m;
}

expect.soft = expect;
