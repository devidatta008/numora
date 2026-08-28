/**
 * Numora — Formula Evaluator
 *
 * Recursive-descent parser → AST → evaluate, with a compile step so a formula
 * is parsed once and evaluated per frame.
 *
 * Supports:
 *  - Arithmetic: + - * / % ^ (** ), unary - + !
 *  - Real implicit multiplication: `2x`, `1/2 m v^2`, `sin(x)cos(x)`, `2PI`
 *  - Comparison / logic: < <= > >= == != && || and the ternary `? :`
 *  - ~70 functions incl. conditionals, special functions and `sum(i,a,b,expr)`
 *  - Math constants (PI, E, TAU) and SI physical constants (c, hbar, k_B, …)
 *  - An explicit symbol-alias table (θ→theta, ω→omega, …)
 *  - A diagnostics channel that reports unresolved symbols instead of guessing
 *
 * Parsing is strict: unconsumed trailing tokens are an error, never silently
 * truncated. Variable lookup is exact (plus the explicit alias table) — there is
 * deliberately no prefix/suffix fallback, because that made `theta` resolve to
 * `t`, the simulation time.
 */

import { PHYSICAL_CONSTANTS } from '../../units';

// ─── AST Node Types ──────────────────────────────────────────────────────────

export type ASTNode =
  | { type: 'number'; value: number }
  | { type: 'variable'; name: string }
  | { type: 'unary'; op: string; operand: ASTNode }
  | { type: 'binary'; op: string; left: ASTNode; right: ASTNode }
  | { type: 'ternary'; cond: ASTNode; then: ASTNode; else: ASTNode }
  | { type: 'call'; name: string; args: ASTNode[] };

// ─── Diagnostics ─────────────────────────────────────────────────────────────

export type DiagnosticKind =
  | 'parse_error'
  | 'unknown_variable'
  | 'unknown_function'
  | 'bad_arity'
  | 'domain_error';

export interface EvalDiagnostic {
  kind: DiagnosticKind;
  message: string;
  /** The offending symbol, when there is one. */
  symbol?: string;
  /** The formula the problem was found in. */
  formula?: string;
}

const MAX_DIAGNOSTICS = 200;
const diagnostics: EvalDiagnostic[] = [];
const seenDiagnostics = new Set<string>();
let currentFormula = '';

function report(kind: DiagnosticKind, message: string, symbol?: string): void {
  const key = `${kind}|${symbol ?? ''}|${message}|${currentFormula}`;
  if (seenDiagnostics.has(key)) return;
  seenDiagnostics.add(key);
  if (diagnostics.length >= MAX_DIAGNOSTICS) {
    diagnostics.shift();
  }
  diagnostics.push({ kind, message, symbol, formula: currentFormula || undefined });
}

/** All diagnostics recorded since the last {@link clearDiagnostics}. */
export function getDiagnostics(): EvalDiagnostic[] {
  return diagnostics.slice();
}

export function clearDiagnostics(): void {
  diagnostics.length = 0;
  seenDiagnostics.clear();
}

/** Evaluate and return the value together with any diagnostics it produced. */
export function evaluateWithDiagnostics(
  formula: string,
  params: Record<string, number>
): { value: number; diagnostics: EvalDiagnostic[] } {
  const before = diagnostics.length;
  const value = evaluate(formula, params);
  return { value, diagnostics: diagnostics.slice(before) };
}

// ─── Constants & Aliases ─────────────────────────────────────────────────────

const MATH_CONSTANTS: Record<string, number> = {
  PI: Math.PI,
  TAU: 2 * Math.PI,
  E: Math.E,
  Infinity: Infinity,
  NaN: NaN,
  DEG: Math.PI / 180,
  RAD: 180 / Math.PI,
};

/**
 * Explicit symbol aliases. Replaces the old fuzzy prefix/suffix matcher, which
 * silently resolved `theta` to `t`. Every entry here is a deliberate mapping.
 */
export const SYMBOL_ALIASES: Record<string, string> = {
  // Greek → ASCII
  'θ': 'theta', 'ϑ': 'theta', 'Θ': 'theta',
  'ω': 'omega', 'Ω': 'omega',
  'φ': 'phi', 'ϕ': 'phi', 'Φ': 'phi',
  'λ': 'wavelength', 'Λ': 'wavelength',
  'α': 'alpha', 'β': 'beta', 'δ': 'delta', 'Δ': 'delta',
  'ε': 'epsilon', 'η': 'eta', 'κ': 'kappa', 'μ': 'mu', 'µ': 'mu',
  'ν': 'nu', 'ρ': 'rho', 'σ': 'sigma', 'Σ': 'sigma', 'τ': 'tau',
  'ψ': 'psi', 'Ψ': 'psi', 'χ': 'chi', 'ξ': 'xi', 'ζ': 'zeta',
  'γ': 'gamma_var', 'Γ': 'gamma_var',
  'π': 'PI',

  // Common compound symbols
  'Δx': 'dx', 'Δy': 'dy', 'Δt': 'dt', 'Δv': 'dv', 'ΔE': 'dE',
  'θ0': 'theta0', 'ω0': 'omega0',

  // Conventional physics spellings → the ids Numora specs use
  'v0': 'initial_velocity',
  'u': 'initial_velocity',
  'theta0_deg': 'theta0',
  'g0': 'gravity',
  'lambda': 'wavelength',
};

// ─── Tokenizer ───────────────────────────────────────────────────────────────

export interface Token {
  type: 'number' | 'ident' | 'op' | 'lparen' | 'rparen' | 'comma' | 'eof';
  value: string;
  /** Character offset in the pre-processed source, for error messages. */
  pos: number;
}

const IDENT_START = /[\p{L}_]/u;
const IDENT_PART = /[\p{L}\p{N}_]/u;

/** Multi-character operators, longest first so `<=` wins over `<`. */
const MULTI_OPS = ['**', '<=', '>=', '==', '!=', '&&', '||'];
const SINGLE_OPS = '+-*/%^<>!?:';

export function tokenize(expr: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;

  while (i < expr.length) {
    const ch = expr[i];

    if (/\s/.test(ch)) { i++; continue; }

    // Number: digits with optional decimal point and scientific notation
    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(expr[i + 1] ?? ''))) {
      const start = i;
      let num = '';
      let seenDot = false;
      while (i < expr.length && (/[0-9]/.test(expr[i]) || (expr[i] === '.' && !seenDot))) {
        if (expr[i] === '.') seenDot = true;
        num += expr[i++];
      }
      // Scientific notation, but only when an exponent digit actually follows —
      // otherwise `2e` in `2 e` (a variable) would swallow the `e`.
      if (i < expr.length && /[eE]/.test(expr[i])) {
        const save = i;
        let exp = expr[i++];
        if (i < expr.length && /[+-]/.test(expr[i])) exp += expr[i++];
        if (i < expr.length && /[0-9]/.test(expr[i])) {
          while (i < expr.length && /[0-9]/.test(expr[i])) exp += expr[i++];
          num += exp;
        } else {
          i = save;
        }
      }
      tokens.push({ type: 'number', value: num, pos: start });
      continue;
    }

    if (IDENT_START.test(ch)) {
      const start = i;
      let ident = '';
      while (i < expr.length && IDENT_PART.test(expr[i])) ident += expr[i++];
      tokens.push({ type: 'ident', value: ident, pos: start });
      continue;
    }

    const two = expr.slice(i, i + 2);
    if (MULTI_OPS.includes(two)) {
      tokens.push({ type: 'op', value: two === '**' ? '^' : two, pos: i });
      i += 2;
      continue;
    }

    if (SINGLE_OPS.includes(ch)) {
      tokens.push({ type: 'op', value: ch, pos: i });
      i++;
      continue;
    }

    if (ch === '(' || ch === '[') { tokens.push({ type: 'lparen', value: '(', pos: i }); i++; continue; }
    if (ch === ')' || ch === ']') { tokens.push({ type: 'rparen', value: ')', pos: i }); i++; continue; }
    if (ch === ',' || ch === ';') { tokens.push({ type: 'comma', value: ',', pos: i }); i++; continue; }

    // `=` on its own is almost always a typo for `==`
    if (ch === '=') { tokens.push({ type: 'op', value: '==', pos: i }); i++; continue; }

    throw new Error(`Unexpected character '${ch}' at position ${i}`);
  }

  tokens.push({ type: 'eof', value: '', pos: expr.length });
  return tokens;
}

// ─── Parser (Recursive Descent) ──────────────────────────────────────────────

class Parser {
  private tokens: Token[];
  private pos = 0;

  constructor(tokens: Token[]) {
    this.tokens = tokens;
  }

  private peek(): Token {
    return this.tokens[this.pos] ?? { type: 'eof', value: '', pos: -1 };
  }

  private consume(): Token {
    return this.tokens[this.pos++] ?? { type: 'eof', value: '', pos: -1 };
  }

  private expect(type: Token['type'], what: string): Token {
    const tok = this.consume();
    if (tok.type !== type) {
      throw new Error(`Expected ${what} but found '${tok.value || 'end of input'}' at position ${tok.pos}`);
    }
    return tok;
  }

  private isOp(...vals: string[]): boolean {
    const t = this.peek();
    return t.type === 'op' && vals.includes(t.value);
  }

  /**
   * Strict entry point: parses a full expression and asserts that every token
   * was consumed. Trailing text is an error, not silent truncation.
   */
  parse(): ASTNode {
    const node = this.parseTernary();
    const trailing = this.peek();
    if (trailing.type !== 'eof') {
      throw new Error(
        `Unexpected trailing '${trailing.value}' at position ${trailing.pos} — the whole expression was not consumed`
      );
    }
    return node;
  }

  /** Used for sub-expressions (call arguments, parentheses) where EOF is wrong. */
  parseExpression(): ASTNode {
    return this.parseTernary();
  }

  // ternary = logicalOr ('?' ternary ':' ternary)?
  private parseTernary(): ASTNode {
    const cond = this.parseLogicalOr();
    if (this.isOp('?')) {
      this.consume();
      const thenBranch = this.parseTernary();
      if (!this.isOp(':')) {
        throw new Error(`Expected ':' to complete the ternary at position ${this.peek().pos}`);
      }
      this.consume();
      const elseBranch = this.parseTernary();
      return { type: 'ternary', cond, then: thenBranch, else: elseBranch };
    }
    return cond;
  }

  private parseLogicalOr(): ASTNode {
    let left = this.parseLogicalAnd();
    while (this.isOp('||')) {
      this.consume();
      left = { type: 'binary', op: '||', left, right: this.parseLogicalAnd() };
    }
    return left;
  }

  private parseLogicalAnd(): ASTNode {
    let left = this.parseEquality();
    while (this.isOp('&&')) {
      this.consume();
      left = { type: 'binary', op: '&&', left, right: this.parseEquality() };
    }
    return left;
  }

  private parseEquality(): ASTNode {
    let left = this.parseComparison();
    while (this.isOp('==', '!=')) {
      const op = this.consume().value;
      left = { type: 'binary', op, left, right: this.parseComparison() };
    }
    return left;
  }

  private parseComparison(): ASTNode {
    let left = this.parseAdditive();
    while (this.isOp('<', '<=', '>', '>=')) {
      const op = this.consume().value;
      left = { type: 'binary', op, left, right: this.parseAdditive() };
    }
    return left;
  }

  private parseAdditive(): ASTNode {
    let left = this.parseMultiplicative();
    while (this.isOp('+', '-')) {
      const op = this.consume().value;
      left = { type: 'binary', op, left, right: this.parseMultiplicative() };
    }
    return left;
  }

  /**
   * True when the upcoming token begins a new factor, which is exactly the
   * condition for implicit multiplication: `2x`, `1/2 m v^2`, `sin(x)cos(x)`.
   */
  private startsFactor(): boolean {
    const t = this.peek();
    return t.type === 'number' || t.type === 'ident' || t.type === 'lparen';
  }

  // multiplicative = power (('*' | '/' | '%') power | <implicit> power)*
  private parseMultiplicative(): ASTNode {
    let left = this.parsePower();

    for (;;) {
      if (this.isOp('*', '/', '%')) {
        const op = this.consume().value;
        left = { type: 'binary', op, left, right: this.parsePower() };
      } else if (this.startsFactor()) {
        // Implicit multiplication — binds exactly like an explicit `*`, so
        // `1/2 m v^2` is ((1/2) * m) * (v^2).
        left = { type: 'binary', op: '*', left, right: this.parsePower() };
      } else {
        return left;
      }
    }
  }

  // unary = ('-' | '+' | '!') unary | power
  private parseUnary(): ASTNode {
    if (this.isOp('-', '+', '!')) {
      const op = this.consume().value;
      const operand = this.parseUnary();
      if (op === '+') return operand;
      return { type: 'unary', op, operand };
    }
    return this.parsePower();
  }

  // power = primary ('^' unary)?   — right-associative; `-x^2` is -(x^2)
  private parsePower(): ASTNode {
    const base = this.parsePrimary();
    if (this.isOp('^')) {
      this.consume();
      return { type: 'binary', op: '^', left: base, right: this.parseUnary() };
    }
    return base;
  }

  private parsePrimary(): ASTNode {
    const tok = this.peek();

    if (tok.type === 'op' && (tok.value === '-' || tok.value === '+' || tok.value === '!')) {
      return this.parseUnary();
    }

    if (tok.type === 'number') {
      this.consume();
      const value = parseFloat(tok.value);
      if (Number.isNaN(value)) {
        throw new Error(`Malformed number '${tok.value}' at position ${tok.pos}`);
      }
      return { type: 'number', value };
    }

    if (tok.type === 'ident') {
      this.consume();
      const name = tok.value;

      if (this.peek().type === 'lparen') {
        this.consume();
        const args: ASTNode[] = [];
        if (this.peek().type !== 'rparen') {
          args.push(this.parseExpression());
          while (this.peek().type === 'comma') {
            this.consume();
            args.push(this.parseExpression());
          }
        }
        this.expect('rparen', `')' to close ${name}(`);
        return { type: 'call', name, args };
      }

      return { type: 'variable', name };
    }

    if (tok.type === 'lparen') {
      this.consume();
      const node = this.parseExpression();
      this.expect('rparen', "')'");
      return node;
    }

    throw new Error(`Unexpected ${tok.type === 'eof' ? 'end of input' : `'${tok.value}'`} at position ${tok.pos}`);
  }
}

// ─── Pre-processor ───────────────────────────────────────────────────────────

/**
 * Normalise common LLM output patterns before tokenizing:
 * `Math.sin` → `sin`, `np.pi` → `PI`, `×`/`·` → `*`, unicode superscripts → `^n`.
 */
export function preprocess(formula: string): string {
  let f = formula;

  f = f.replace(/\bMath\s*\./g, '');
  f = f.replace(/\bnp\s*\./g, '');
  f = f.replace(/\bmath\s*\./g, '');

  // Unicode operators
  f = f.replace(/[×⋅·∙]/g, '*');
  f = f.replace(/÷/g, '/');
  f = f.replace(/[−–—]/g, '-');
  f = f.replace(/≤/g, '<=').replace(/≥/g, '>=').replace(/≠/g, '!=');

  // √ needs an explicit call: `√(x)` → `sqrt(x)`, and a bare `√x` → `sqrt(x)`.
  f = f.replace(/√\s*\(/g, 'sqrt(');
  f = f.replace(/√\s*([\p{L}_][\p{L}\p{N}_]*|[0-9.]+)/gu, 'sqrt($1)');

  // Unicode superscripts → explicit powers (x² → x^2)
  const SUPERS: Record<string, string> = {
    '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
    '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
  };
  f = f.replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹]+/g, (m) => '^' + [...m].map((c) => SUPERS[c]).join(''));

  // Word forms
  f = f.replace(/\bpi\b/g, 'PI');
  f = f.replace(/\btrue\b/gi, '1');
  f = f.replace(/\bfalse\b/gi, '0');
  f = f.replace(/\band\b/g, '&&');
  f = f.replace(/\bor\b/g, '||');
  f = f.replace(/\bnot\s+/g, '!');

  return f;
}

// ─── Special Functions ───────────────────────────────────────────────────────

const LANCZOS_G = 7;
const LANCZOS_C = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** Gamma function via the Lanczos approximation (≈1e-15 relative accuracy). */
export function gammaFn(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x < 0.5) {
    // Reflection formula
    return Math.PI / (Math.sin(Math.PI * x) * gammaFn(1 - x));
  }
  const z = x - 1;
  let a = LANCZOS_C[0];
  const t = z + LANCZOS_G + 0.5;
  for (let i = 1; i < LANCZOS_G + 2; i++) a += LANCZOS_C[i] / (z + i);
  return Math.sqrt(2 * Math.PI) * Math.pow(t, z + 0.5) * Math.exp(-t) * a;
}

export function lnGamma(x: number): number {
  if (x <= 0) return Math.log(Math.abs(gammaFn(x)));
  const z = x - 1;
  let a = LANCZOS_C[0];
  const t = z + LANCZOS_G + 0.5;
  for (let i = 1; i < LANCZOS_G + 2; i++) a += LANCZOS_C[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Regularised lower incomplete gamma P(a,x), series + continued fraction. */
function gammaP(a: number, x: number): number {
  if (x < 0 || a <= 0) return NaN;
  if (x === 0) return 0;
  if (x < a + 1) {
    // Series representation
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let n = 0; n < 500; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-16) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - lnGamma(a));
  }
  // Continued fraction for Q(a,x), then P = 1 - Q
  const TINY = 1e-300;
  let b = x + 1 - a;
  let c = 1 / TINY;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 500; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < TINY) d = TINY;
    c = b + an / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-16) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - lnGamma(a)) * h;
  return 1 - q;
}

/** Error function, accurate to ~1e-15 (via the incomplete gamma function). */
export function erf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x === 0) return 0;
  return x < 0 ? -gammaP(0.5, x * x) : gammaP(0.5, x * x);
}

export function erfc(x: number): number {
  return 1 - erf(x);
}

/** Bessel function of the first kind, order 0 (Numerical Recipes fit). */
export function besselJ0(x: number): number {
  const ax = Math.abs(x);
  if (ax < 8) {
    const y = x * x;
    const p1 = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * -184.9052456))));
    const p2 = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
    return p1 / p2;
  }
  const z = 8 / ax;
  const y = z * z;
  const xx = ax - 0.785398164;
  const p1 = 1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
  const p2 = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 + y * -0.934935152e-7)));
  return Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * p1 - z * Math.sin(xx) * p2);
}

/** Bessel function of the first kind, order 1 (Numerical Recipes fit). */
export function besselJ1(x: number): number {
  const ax = Math.abs(x);
  if (ax < 8) {
    const y = x * x;
    const p1 = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606)))));
    const p2 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))));
    return p1 / p2;
  }
  const z = 8 / ax;
  const y = z * z;
  const xx = ax - 2.356194491;
  const p1 = 1 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
  const p2 = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
  const ans = Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * p1 - z * Math.sin(xx) * p2);
  return x < 0 ? -ans : ans;
}

/** Physicists' Hermite polynomial Hₙ(x): H₀=1, H₁=2x, Hₙ₊₁=2xHₙ−2nHₙ₋₁. */
export function hermite(n: number, x: number): number {
  const k = Math.round(n);
  if (!Number.isFinite(k) || k < 0) return NaN;
  if (k === 0) return 1;
  let hPrev = 1;
  let h = 2 * x;
  for (let i = 1; i < k; i++) {
    const next = 2 * x * h - 2 * i * hPrev;
    hPrev = h;
    h = next;
  }
  return h;
}

/** Laguerre polynomial Lₙ(x) (or the generalised Lₙ^α(x) when α is given). */
export function laguerre(n: number, x: number, alpha = 0): number {
  const k = Math.round(n);
  if (!Number.isFinite(k) || k < 0) return NaN;
  if (k === 0) return 1;
  let lPrev = 1;
  let l = 1 + alpha - x;
  for (let i = 1; i < k; i++) {
    const next = ((2 * i + 1 + alpha - x) * l - (i + alpha) * lPrev) / (i + 1);
    lPrev = l;
    l = next;
  }
  return l;
}

/** Legendre polynomial Pₙ(x) via Bonnet's recurrence. */
export function legendre(n: number, x: number): number {
  const k = Math.round(n);
  if (!Number.isFinite(k) || k < 0) return NaN;
  if (k === 0) return 1;
  let pPrev = 1;
  let p = x;
  for (let i = 1; i < k; i++) {
    const next = ((2 * i + 1) * x * p - i * pPrev) / (i + 1);
    pPrev = p;
    p = next;
  }
  return p;
}

export function factorial(n: number): number {
  if (!Number.isFinite(n) || n < 0) return NaN;
  if (Number.isInteger(n)) {
    if (n > 170) return Infinity;
    let acc = 1;
    for (let i = 2; i <= n; i++) acc *= i;
    return acc;
  }
  return gammaFn(n + 1);
}

/** Floor-modulo, so `mod(-1, 3) === 2` (unlike JS `%`). */
export function floorMod(a: number, b: number): number {
  if (b === 0) return NaN;
  return a - Math.floor(a / b) * b;
}

// ─── Function Table ──────────────────────────────────────────────────────────

interface FnSpec {
  /** Minimum accepted argument count. */
  min: number;
  /** Maximum accepted argument count (Infinity for variadic). */
  max: number;
  fn: (args: number[]) => number;
}

const truthy = (v: number): boolean => Number.isFinite(v) && v !== 0;

const FUNCTIONS: Record<string, FnSpec> = {
  // Trigonometry
  sin: { min: 1, max: 1, fn: (a) => Math.sin(a[0]) },
  cos: { min: 1, max: 1, fn: (a) => Math.cos(a[0]) },
  tan: { min: 1, max: 1, fn: (a) => Math.tan(a[0]) },
  asin: { min: 1, max: 1, fn: (a) => Math.asin(a[0]) },
  acos: { min: 1, max: 1, fn: (a) => Math.acos(a[0]) },
  atan: { min: 1, max: 1, fn: (a) => Math.atan(a[0]) },
  atan2: { min: 2, max: 2, fn: (a) => Math.atan2(a[0], a[1]) },
  sec: { min: 1, max: 1, fn: (a) => 1 / Math.cos(a[0]) },
  csc: { min: 1, max: 1, fn: (a) => 1 / Math.sin(a[0]) },
  cot: { min: 1, max: 1, fn: (a) => 1 / Math.tan(a[0]) },
  sinh: { min: 1, max: 1, fn: (a) => Math.sinh(a[0]) },
  cosh: { min: 1, max: 1, fn: (a) => Math.cosh(a[0]) },
  tanh: { min: 1, max: 1, fn: (a) => Math.tanh(a[0]) },
  asinh: { min: 1, max: 1, fn: (a) => Math.asinh(a[0]) },
  acosh: { min: 1, max: 1, fn: (a) => Math.acosh(a[0]) },
  atanh: { min: 1, max: 1, fn: (a) => Math.atanh(a[0]) },
  /** sinc(x) = sin(x)/x, with the removable singularity filled in. */
  sinc: { min: 1, max: 1, fn: (a) => (a[0] === 0 ? 1 : Math.sin(a[0]) / a[0]) },
  degrees: { min: 1, max: 1, fn: (a) => (a[0] * 180) / Math.PI },
  radians: { min: 1, max: 1, fn: (a) => (a[0] * Math.PI) / 180 },

  // Powers, roots, logs
  sqrt: { min: 1, max: 1, fn: (a) => Math.sqrt(a[0]) },
  cbrt: { min: 1, max: 1, fn: (a) => Math.cbrt(a[0]) },
  pow: { min: 2, max: 2, fn: (a) => Math.pow(a[0], a[1]) },
  exp: { min: 1, max: 1, fn: (a) => Math.exp(a[0]) },
  ln: { min: 1, max: 1, fn: (a) => Math.log(a[0]) },
  log: { min: 1, max: 2, fn: (a) => (a.length === 2 ? Math.log(a[0]) / Math.log(a[1]) : Math.log(a[0])) },
  log10: { min: 1, max: 1, fn: (a) => Math.log10(a[0]) },
  log2: { min: 1, max: 1, fn: (a) => Math.log2(a[0]) },

  // Rounding, sign, ranges
  abs: { min: 1, max: 1, fn: (a) => Math.abs(a[0]) },
  ceil: { min: 1, max: 1, fn: (a) => Math.ceil(a[0]) },
  floor: { min: 1, max: 1, fn: (a) => Math.floor(a[0]) },
  round: { min: 1, max: 1, fn: (a) => Math.round(a[0]) },
  trunc: { min: 1, max: 1, fn: (a) => Math.trunc(a[0]) },
  sign: { min: 1, max: 1, fn: (a) => Math.sign(a[0]) },
  sgn: { min: 1, max: 1, fn: (a) => Math.sign(a[0]) },
  min: { min: 1, max: Infinity, fn: (a) => Math.min(...a) },
  max: { min: 1, max: Infinity, fn: (a) => Math.max(...a) },
  clamp: { min: 3, max: 3, fn: (a) => Math.min(Math.max(a[0], a[1]), a[2]) },
  mod: { min: 2, max: 2, fn: (a) => floorMod(a[0], a[1]) },
  lerp: { min: 3, max: 3, fn: (a) => a[0] + (a[1] - a[0]) * a[2] },
  hypot: { min: 1, max: Infinity, fn: (a) => Math.hypot(...a) },

  // Step / conditional helpers
  heaviside: { min: 1, max: 2, fn: (a) => (a[0] > 0 ? 1 : a[0] < 0 ? 0 : (a[1] ?? 0.5)) },
  step: { min: 1, max: 1, fn: (a) => (a[0] >= 0 ? 1 : 0) },
  rect: { min: 1, max: 1, fn: (a) => (Math.abs(a[0]) <= 0.5 ? 1 : 0) },

  // Special functions
  erf: { min: 1, max: 1, fn: (a) => erf(a[0]) },
  erfc: { min: 1, max: 1, fn: (a) => erfc(a[0]) },
  gamma: { min: 1, max: 1, fn: (a) => gammaFn(a[0]) },
  lngamma: { min: 1, max: 1, fn: (a) => lnGamma(a[0]) },
  factorial: { min: 1, max: 1, fn: (a) => factorial(a[0]) },
  besselj0: { min: 1, max: 1, fn: (a) => besselJ0(a[0]) },
  besselj1: { min: 1, max: 1, fn: (a) => besselJ1(a[0]) },
  hermite: { min: 2, max: 2, fn: (a) => hermite(a[0], a[1]) },
  laguerre: { min: 2, max: 3, fn: (a) => laguerre(a[0], a[1], a[2] ?? 0) },
  legendre: { min: 2, max: 2, fn: (a) => legendre(a[0], a[1]) },
  binomial: {
    min: 2, max: 2,
    fn: (a) => Math.round(Math.exp(lnGamma(a[0] + 1) - lnGamma(a[1] + 1) - lnGamma(a[0] - a[1] + 1))),
  },

  // Vector helpers (flat argument lists)
  norm: { min: 1, max: Infinity, fn: (a) => Math.hypot(...a) },
  dot: {
    min: 2, max: Infinity,
    fn: (a) => {
      if (a.length % 2 !== 0) return NaN;
      const n = a.length / 2;
      let sum = 0;
      for (let i = 0; i < n; i++) sum += a[i] * a[n + i];
      return sum;
    },
  },
  /** 2D: the scalar z-component. 3D: the magnitude of the cross product. */
  cross: {
    min: 4, max: 6,
    fn: (a) => {
      if (a.length === 4) return a[0] * a[3] - a[1] * a[2];
      if (a.length === 6) {
        const cx = a[1] * a[5] - a[2] * a[4];
        const cy = a[2] * a[3] - a[0] * a[5];
        const cz = a[0] * a[4] - a[1] * a[3];
        return Math.hypot(cx, cy, cz);
      }
      return NaN;
    },
  },
};

/** Functions that need unevaluated arguments (short-circuit or index binding). */
const LAZY_FUNCTIONS = new Set(['if', 'piecewise', 'sum', 'prod', 'product']);

// ─── Evaluator ───────────────────────────────────────────────────────────────

function lookupVariable(name: string, params: Record<string, number>): number {
  const direct = params[name];
  if (typeof direct === 'number') return direct;

  const alias = SYMBOL_ALIASES[name];
  if (alias !== undefined) {
    const viaAlias = params[alias];
    if (typeof viaAlias === 'number') return viaAlias;
    if (alias in MATH_CONSTANTS) return MATH_CONSTANTS[alias];
  }

  if (name in MATH_CONSTANTS) return MATH_CONSTANTS[name];
  if (name in PHYSICAL_CONSTANTS) return PHYSICAL_CONSTANTS[name].value;

  report('unknown_variable', `Unresolved symbol '${name}'`, name);
  return NaN;
}

function evaluateLazyCall(node: Extract<ASTNode, { type: 'call' }>, params: Record<string, number>): number {
  const name = node.name.toLowerCase();
  const args = node.args;

  if (name === 'if') {
    if (args.length !== 3) {
      report('bad_arity', `if() takes 3 arguments, got ${args.length}`, 'if');
      return NaN;
    }
    return truthy(evaluateAST(args[0], params))
      ? evaluateAST(args[1], params)
      : evaluateAST(args[2], params);
  }

  if (name === 'piecewise') {
    // piecewise(cond1, val1, cond2, val2, …, [default])
    if (args.length < 2) {
      report('bad_arity', `piecewise() needs at least a condition and a value`, 'piecewise');
      return NaN;
    }
    let i = 0;
    for (; i + 1 < args.length; i += 2) {
      if (truthy(evaluateAST(args[i], params))) return evaluateAST(args[i + 1], params);
    }
    return i < args.length ? evaluateAST(args[i], params) : NaN;
  }

  // sum(i, a, b, expr) / prod(i, a, b, expr)
  if (args.length !== 4) {
    report('bad_arity', `${name}() takes 4 arguments: index, from, to, expression`, name);
    return NaN;
  }
  const idxNode = args[0];
  if (idxNode.type !== 'variable') {
    report('domain_error', `${name}()'s first argument must be a bare index name`, name);
    return NaN;
  }
  const from = Math.round(evaluateAST(args[1], params));
  const to = Math.round(evaluateAST(args[2], params));
  if (!Number.isFinite(from) || !Number.isFinite(to)) return NaN;

  const MAX_TERMS = 20000;
  if (to - from > MAX_TERMS) {
    report('domain_error', `${name}() bounded to ${MAX_TERMS} terms (asked for ${to - from + 1})`, name);
    return NaN;
  }

  const isProduct = name !== 'sum';
  let acc = isProduct ? 1 : 0;
  // Shadow the index in a child scope so the caller's params are untouched.
  const scope: Record<string, number> = Object.create(null);
  for (const k of Object.keys(params)) scope[k] = params[k];
  for (let i = from; i <= to; i++) {
    scope[idxNode.name] = i;
    const term = evaluateAST(args[3], scope);
    if (isProduct) acc *= term; else acc += term;
  }
  return acc;
}

export function evaluateAST(node: ASTNode, params: Record<string, number>): number {
  switch (node.type) {
    case 'number':
      return node.value;

    case 'variable':
      return lookupVariable(node.name, params);

    case 'unary': {
      const v = evaluateAST(node.operand, params);
      if (node.op === '-') return -v;
      if (node.op === '!') return truthy(v) ? 0 : 1;
      return v;
    }

    case 'ternary':
      return truthy(evaluateAST(node.cond, params))
        ? evaluateAST(node.then, params)
        : evaluateAST(node.else, params);

    case 'binary': {
      // Short-circuit the logical operators before touching the right side.
      if (node.op === '&&') {
        return truthy(evaluateAST(node.left, params)) && truthy(evaluateAST(node.right, params)) ? 1 : 0;
      }
      if (node.op === '||') {
        return truthy(evaluateAST(node.left, params)) || truthy(evaluateAST(node.right, params)) ? 1 : 0;
      }

      const l = evaluateAST(node.left, params);
      const r = evaluateAST(node.right, params);
      switch (node.op) {
        case '+': return l + r;
        case '-': return l - r;
        case '*': return l * r;
        case '/': return l / r;
        case '%': return l % r;
        case '^': return Math.pow(l, r);
        case '<': return l < r ? 1 : 0;
        case '<=': return l <= r ? 1 : 0;
        case '>': return l > r ? 1 : 0;
        case '>=': return l >= r ? 1 : 0;
        case '==': return l === r ? 1 : 0;
        case '!=': return l !== r ? 1 : 0;
        default:
          report('parse_error', `Unknown operator '${node.op}'`, node.op);
          return NaN;
      }
    }

    case 'call': {
      const name = node.name.toLowerCase();

      if (LAZY_FUNCTIONS.has(name)) return evaluateLazyCall(node, params);

      const spec = FUNCTIONS[name];
      if (!spec) {
        report('unknown_function', `Unknown function '${node.name}'`, node.name);
        return NaN;
      }
      if (node.args.length < spec.min || node.args.length > spec.max) {
        const want = spec.max === Infinity ? `at least ${spec.min}` : spec.min === spec.max ? `${spec.min}` : `${spec.min}–${spec.max}`;
        report('bad_arity', `${node.name}() takes ${want} argument(s), got ${node.args.length}`, node.name);
        return NaN;
      }
      const args = node.args.map((a) => evaluateAST(a, params));
      return spec.fn(args);
    }

    default:
      return NaN;
  }
}

// ─── Compilation & Cache ─────────────────────────────────────────────────────

export type CompiledFormula = (params: Record<string, number>) => number;

const AST_CACHE = new Map<string, ASTNode>();
const MAX_CACHE = 512;

/** Parse a formula to an AST, memoised. Throws on a parse error. */
export function parseFormula(formula: string): ASTNode {
  const cached = AST_CACHE.get(formula);
  if (cached) return cached;

  const ast = new Parser(tokenize(preprocess(formula))).parse();

  if (AST_CACHE.size >= MAX_CACHE) {
    const oldest = AST_CACHE.keys().next().value;
    if (oldest !== undefined) AST_CACHE.delete(oldest);
  }
  AST_CACHE.set(formula, ast);
  return ast;
}

/**
 * Parse once, evaluate many — required for 60fps with thousands of shapes.
 * Throws if the formula does not parse; use {@link tryCompile} to get `null`.
 */
export function compile(formula: string): CompiledFormula {
  const ast = parseFormula(formula);
  return (params: Record<string, number>) => {
    const prev = currentFormula;
    currentFormula = formula;
    try {
      const v = evaluateAST(ast, params);
      return Number.isFinite(v) ? v : NaN;
    } finally {
      currentFormula = prev;
    }
  };
}

/** Non-throwing {@link compile}; records a diagnostic and returns null. */
export function tryCompile(formula: string): CompiledFormula | null {
  try {
    return compile(formula);
  } catch (err) {
    const prev = currentFormula;
    currentFormula = formula;
    report('parse_error', err instanceof Error ? err.message : String(err));
    currentFormula = prev;
    return null;
  }
}

// ─── Public API ──────────────────────────────────────────────────────────────

/**
 * Parse and evaluate a formula with variable substitution.
 * Returns NaN (and records a diagnostic) rather than throwing.
 *
 * @example evaluate("1/2 m v^2", { m: 2, v: 3 })  // → 9
 */
export function evaluate(formula: string, params: Record<string, number>): number {
  if (typeof formula !== 'string' || formula.trim() === '') return NaN;
  const prev = currentFormula;
  currentFormula = formula;
  try {
    const ast = parseFormula(formula);
    const result = evaluateAST(ast, params);
    return Number.isFinite(result) ? result : NaN;
  } catch (err) {
    report('parse_error', err instanceof Error ? err.message : String(err));
    return NaN;
  } finally {
    currentFormula = prev;
  }
}

/** Evaluate a formula over a range of x, dropping non-finite samples. */
export function evaluateOverRange(
  formula: string,
  xVar: string,
  xMin: number,
  xMax: number,
  numPoints: number,
  params: Record<string, number>
): { x: number[]; y: number[] } {
  const xData: number[] = [];
  const yData: number[] = [];
  const n = Math.max(1, Math.floor(numPoints));
  const dx = (xMax - xMin) / Math.max(n - 1, 1);

  const fn = tryCompile(formula);
  if (!fn) return { x: [], y: [] };

  const evalParams: Record<string, number> = { ...params };
  for (let i = 0; i < n; i++) {
    const xVal = xMin + i * dx;
    evalParams[xVar] = xVal;
    const yVal = fn(evalParams);
    if (Number.isFinite(yVal)) {
      xData.push(xVal);
      yData.push(yVal);
    }
  }

  return { x: xData, y: yData };
}

/** Evaluate a formula over a 2D grid. Row 0 is yRange[0]; non-finite → 0. */
export function evaluateOver2DGrid(
  formula: string,
  xVar: string,
  yVar: string,
  xRange: [number, number],
  yRange: [number, number],
  resolution: [number, number],
  params: Record<string, number>
): number[][] {
  const cols = Math.max(1, Math.floor(resolution[0]));
  const rows = Math.max(1, Math.floor(resolution[1]));
  const dx = (xRange[1] - xRange[0]) / Math.max(cols - 1, 1);
  const dy = (yRange[1] - yRange[0]) / Math.max(rows - 1, 1);

  const fn = tryCompile(formula);
  if (!fn) return [];

  const evalParams: Record<string, number> = { ...params };
  const grid: number[][] = [];

  for (let r = 0; r < rows; r++) {
    const row: number[] = new Array(cols);
    evalParams[yVar] = yRange[0] + r * dy;
    for (let c = 0; c < cols; c++) {
      evalParams[xVar] = xRange[0] + c * dx;
      const val = fn(evalParams);
      row[c] = Number.isFinite(val) ? val : 0;
    }
    grid.push(row);
  }

  return grid;
}

/** Every free variable in a formula that the given params do not supply. */
export function findUnresolvedSymbols(formula: string, params: Record<string, number>): string[] {
  let ast: ASTNode;
  try {
    ast = parseFormula(formula);
  } catch {
    return [];
  }

  const unresolved = new Set<string>();
  const bound = new Set<string>();

  const walk = (node: ASTNode): void => {
    switch (node.type) {
      case 'variable': {
        const n = node.name;
        if (bound.has(n) || n in params) return;
        const alias = SYMBOL_ALIASES[n];
        if (alias && (alias in params || alias in MATH_CONSTANTS)) return;
        if (n in MATH_CONSTANTS || n in PHYSICAL_CONSTANTS) return;
        unresolved.add(n);
        return;
      }
      case 'unary':
        walk(node.operand);
        return;
      case 'binary':
        walk(node.left);
        walk(node.right);
        return;
      case 'ternary':
        walk(node.cond);
        walk(node.then);
        walk(node.else);
        return;
      case 'call': {
        const lname = node.name.toLowerCase();
        if ((lname === 'sum' || lname === 'prod' || lname === 'product') && node.args[0]?.type === 'variable') {
          const idx = node.args[0].name;
          const wasBound = bound.has(idx);
          bound.add(idx);
          for (let i = 1; i < node.args.length; i++) walk(node.args[i]);
          if (!wasBound) bound.delete(idx);
          return;
        }
        for (const a of node.args) walk(a);
        return;
      }
      default:
        return;
    }
  };

  walk(ast);
  return [...unresolved];
}

/** True when the formula parses and every symbol in it resolves. */
export function isEvaluable(formula: string, params: Record<string, number>): boolean {
  try {
    parseFormula(formula);
  } catch {
    return false;
  }
  return findUnresolvedSymbols(formula, params).length === 0;
}

export { MATH_CONSTANTS, FUNCTIONS };
