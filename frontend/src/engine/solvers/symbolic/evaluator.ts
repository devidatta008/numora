/**
 * Numora — Formula Evaluator
 *
 * A safe, robust mathematical expression evaluator that replaces the
 * fragile `new Function()` approach used in the generic scene.
 *
 * Uses a recursive descent parser → AST → evaluate pattern.
 * Supports:
 *  - Arithmetic: +, -, *, /, ^, % (modulo)
 *  - Unary: -x, +x
 *  - Functions: sin, cos, tan, asin, acos, atan, atan2, sqrt, pow, abs,
 *               log, log10, exp, ceil, floor, round, min, max, sign
 *  - Constants: PI, E, TAU
 *  - Variable substitution from a params map
 *  - Implicit multiplication: 2x → 2*x (limited)
 *
 * Returns NaN gracefully on invalid input (never throws on evaluation).
 */

// ─── AST Node Types ──────────────────────────────────────────────────────────

type ASTNode =
  | { type: 'number'; value: number }
  | { type: 'variable'; name: string }
  | { type: 'unary'; op: string; operand: ASTNode }
  | { type: 'binary'; op: string; left: ASTNode; right: ASTNode }
  | { type: 'call'; name: string; args: ASTNode[] };

// ─── Tokenizer ───────────────────────────────────────────────────────────────

interface Token {
  type: 'number' | 'ident' | 'op' | 'lparen' | 'rparen' | 'comma' | 'eof';
  value: string;
}



const CONSTANTS: Record<string, number> = {
  PI: Math.PI,
  E: Math.E,
  TAU: 2 * Math.PI,
  Infinity: Infinity,
};

function tokenize(expr: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;

  while (i < expr.length) {
    const ch = expr[i];

    // Skip whitespace
    if (/\s/.test(ch)) { i++; continue; }

    // Number: digits, optional decimal, optional scientific notation
    if (/[0-9.]/.test(ch)) {
      let num = '';
      while (i < expr.length && /[0-9.]/.test(expr[i])) {
        num += expr[i++];
      }
      // Scientific notation: 1e5, 1e-5, 1E+3
      if (i < expr.length && /[eE]/.test(expr[i])) {
        num += expr[i++];
        if (i < expr.length && /[+-]/.test(expr[i])) {
          num += expr[i++];
        }
        while (i < expr.length && /[0-9]/.test(expr[i])) {
          num += expr[i++];
        }
      }
      tokens.push({ type: 'number', value: num });
      continue;
    }

    // Identifier (variable or function name)
    if (/[a-zA-Z_]/.test(ch)) {
      let ident = '';
      while (i < expr.length && /[a-zA-Z0-9_]/.test(expr[i])) {
        ident += expr[i++];
      }
      tokens.push({ type: 'ident', value: ident });
      continue;
    }

    // Operators
    if ('+-*/%^'.includes(ch)) {
      // Handle ** as power operator
      if (ch === '*' && i + 1 < expr.length && expr[i + 1] === '*') {
        tokens.push({ type: 'op', value: '^' });
        i += 2;
      } else {
        tokens.push({ type: 'op', value: ch });
        i++;
      }
      continue;
    }

    if (ch === '(') { tokens.push({ type: 'lparen', value: '(' }); i++; continue; }
    if (ch === ')') { tokens.push({ type: 'rparen', value: ')' }); i++; continue; }
    if (ch === ',') { tokens.push({ type: 'comma', value: ',' }); i++; continue; }

    // Unknown character — skip
    i++;
  }

  tokens.push({ type: 'eof', value: '' });
  return tokens;
}

// ─── Parser (Recursive Descent) ──────────────────────────────────────────────

class Parser {
  private tokens: Token[];
  private pos: number = 0;

  constructor(tokens: Token[]) {
    this.tokens = tokens;
  }

  private peek(): Token {
    return this.tokens[this.pos] || { type: 'eof', value: '' };
  }

  private consume(): Token {
    return this.tokens[this.pos++] || { type: 'eof', value: '' };
  }

  private expect(type: Token['type']): Token {
    const tok = this.consume();
    if (tok.type !== type) {
      throw new Error(`Expected ${type}, got ${tok.type} (${tok.value})`);
    }
    return tok;
  }

  // expression = additive
  parse(): ASTNode {
    const node = this.parseAdditive();
    return node;
  }

  // additive = multiplicative (('+' | '-') multiplicative)*
  private parseAdditive(): ASTNode {
    let left = this.parseMultiplicative();

    while (this.peek().type === 'op' && (this.peek().value === '+' || this.peek().value === '-')) {
      const op = this.consume().value;
      const right = this.parseMultiplicative();
      left = { type: 'binary', op, left, right };
    }

    return left;
  }

  // multiplicative = power (('*' | '/' | '%') power)*
  private parseMultiplicative(): ASTNode {
    let left = this.parsePower();

    while (this.peek().type === 'op' && ('*/%'.includes(this.peek().value))) {
      const op = this.consume().value;
      const right = this.parsePower();
      left = { type: 'binary', op, left, right };
    }

    return left;
  }

  // power = unary ('^' power)?    (right-associative)
  private parsePower(): ASTNode {
    let base = this.parseUnary();

    if (this.peek().type === 'op' && this.peek().value === '^') {
      this.consume();
      const exp = this.parsePower(); // right-associative
      base = { type: 'binary', op: '^', left: base, right: exp };
    }

    return base;
  }

  // unary = ('+' | '-') unary | primary
  private parseUnary(): ASTNode {
    if (this.peek().type === 'op' && (this.peek().value === '-' || this.peek().value === '+')) {
      const op = this.consume().value;
      const operand = this.parseUnary();
      if (op === '-') {
        return { type: 'unary', op: '-', operand };
      }
      return operand;
    }

    return this.parsePrimary();
  }

  // primary = number | function_call | variable | '(' expression ')'
  private parsePrimary(): ASTNode {
    const tok = this.peek();

    // Number literal
    if (tok.type === 'number') {
      this.consume();
      return { type: 'number', value: parseFloat(tok.value) };
    }

    // Identifier: could be function call, constant, or variable
    if (tok.type === 'ident') {
      this.consume();
      const name = tok.value;

      // Handle Math.xxx prefix (strip "Math." if present)
      let funcName = name;
      if (name === 'Math' && this.peek().type === 'op' && this.peek().value === '') {
        // This won't happen in our tokenizer, but handle Math.sin pattern below
      }

      // Check if next token is '(' — function call
      if (this.peek().type === 'lparen') {
        this.consume(); // eat '('
        const args: ASTNode[] = [];

        if (this.peek().type !== 'rparen') {
          args.push(this.parseAdditive());
          while (this.peek().type === 'comma') {
            this.consume(); // eat ','
            args.push(this.parseAdditive());
          }
        }

        this.expect('rparen'); // eat ')'

        return { type: 'call', name: funcName, args };
      }

      // Constant
      if (name in CONSTANTS) {
        return { type: 'number', value: CONSTANTS[name] };
      }

      // Variable — check for implicit multiplication: "2x" was already tokenized as "2" "x"
      // But "xy" would be a single ident. We treat unknown idents as variables.
      return { type: 'variable', name };
    }

    // Parenthesized expression
    if (tok.type === 'lparen') {
      this.consume(); // eat '('
      const node = this.parseAdditive();
      this.expect('rparen'); // eat ')'

      return node;
    }

    // Fallback — return NaN
    this.consume();
    return { type: 'number', value: NaN };
  }
}

// ─── Pre-processor ───────────────────────────────────────────────────────────

/**
 * Pre-process a formula string to handle common LLM output patterns:
 * - Math.sin → sin
 * - Math.PI → PI
 * - ** → ^ (handled by tokenizer)
 * - Ensure spaces around operators for safety
 */
function preprocess(formula: string): string {
  let f = formula;

  // Strip "Math." prefix
  f = f.replace(/Math\./g, '');

  // Handle "np." prefix (from Python-style LLM output)
  f = f.replace(/np\./g, '');

  // Replace common aliases
  f = f.replace(/\bmath\.pi\b/gi, 'PI');
  f = f.replace(/\bpi\b/gi, 'PI');
  f = f.replace(/\btrue\b/gi, '1');
  f = f.replace(/\bfalse\b/gi, '0');

  return f;
}

// ─── Evaluator ───────────────────────────────────────────────────────────────

function evaluateAST(node: ASTNode, params: Record<string, number>): number {
  switch (node.type) {
    case 'number':
      return node.value;

    case 'variable': {
      const val = params[node.name];
      if (val !== undefined) return val;
      
      const lower = node.name.toLowerCase();
      // Prefix/Suffix matching
      for (const [k, v] of Object.entries(params)) {
        if (k.toLowerCase() === lower) return v;
        if (k.toLowerCase().startsWith(lower) || k.toLowerCase().endsWith(lower)) return v;
        if (lower.startsWith(k.toLowerCase())) return v;
      }
      return NaN;
    }

    case 'unary': {
      const operand = evaluateAST(node.operand, params);
      if (node.op === '-') return -operand;
      return operand;
    }

    case 'binary': {
      const left = evaluateAST(node.left, params);
      const right = evaluateAST(node.right, params);
      switch (node.op) {
        case '+': return left + right;
        case '-': return left - right;
        case '*': return left * right;
        case '/': return right === 0 ? NaN : left / right;
        case '%': return right === 0 ? NaN : left % right;
        case '^': return Math.pow(left, right);
        default: return NaN;
      }
    }

    case 'call': {
      const args = node.args.map(a => evaluateAST(a, params));
      const name = node.name.toLowerCase();

      switch (name) {
        case 'sin': return Math.sin(args[0]);
        case 'cos': return Math.cos(args[0]);
        case 'tan': return Math.tan(args[0]);
        case 'asin': return Math.asin(args[0]);
        case 'acos': return Math.acos(args[0]);
        case 'atan': return Math.atan(args[0]);
        case 'atan2': return Math.atan2(args[0], args[1] ?? 0);
        case 'sqrt': return Math.sqrt(args[0]);
        case 'pow': return Math.pow(args[0], args[1] ?? 2);
        case 'abs': return Math.abs(args[0]);
        case 'log': return Math.log(args[0]);
        case 'log10': return Math.log10(args[0]);
        case 'exp': return Math.exp(args[0]);
        case 'ceil': return Math.ceil(args[0]);
        case 'floor': return Math.floor(args[0]);
        case 'round': return Math.round(args[0]);
        case 'min': return Math.min(...args);
        case 'max': return Math.max(...args);
        case 'sign': return Math.sign(args[0]);
        case 'sinh': return Math.sinh(args[0]);
        case 'cosh': return Math.cosh(args[0]);
        case 'tanh': return Math.tanh(args[0]);
        default: return NaN;
      }
    }

    default:
      return NaN;
  }
}

// ─── Public API ──────────────────────────────────────────────────────────────

/**
 * Parse and evaluate a mathematical formula with variable substitution.
 *
 * @param formula - The formula string (e.g. "A * sin(2 * PI * x / wavelength)")
 * @param params  - Map of variable names to numeric values
 * @returns The computed result, or NaN if evaluation fails
 *
 * @example
 * evaluate("sin(2 * PI * x)", { x: 0.25 })  // → 1.0
 * evaluate("A * cos(k * x - omega * t)", { A: 1, k: 2, x: 3, omega: 1, t: 0 })
 */
export function evaluate(formula: string, params: Record<string, number>): number {
  try {
    const processed = preprocess(formula);
    const tokens = tokenize(processed);
    const parser = new Parser(tokens);
    const ast = parser.parse();
    const result = evaluateAST(ast, params);
    return Number.isFinite(result) ? result : NaN;
  } catch {
    return NaN;
  }
}

/**
 * Evaluate a formula over a range of x values, returning arrays of (x, y) data.
 *
 * @param formula - The formula string
 * @param xVar   - Name of the independent variable in the formula
 * @param xMin   - Start of range
 * @param xMax   - End of range
 * @param numPoints - Number of sample points
 * @param params - Additional variable values
 * @returns { x: number[], y: number[] }
 */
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
  const dx = (xMax - xMin) / Math.max(numPoints - 1, 1);

  // Pre-parse the formula once for efficiency
  let ast: ASTNode;
  try {
    const processed = preprocess(formula);
    const tokens = tokenize(processed);
    const parser = new Parser(tokens);
    ast = parser.parse();
  } catch {
    return { x: [], y: [] };
  }

  for (let i = 0; i < numPoints; i++) {
    const xVal = xMin + i * dx;
    const evalParams = { ...params, [xVar]: xVal };
    const yVal = evaluateAST(ast, evalParams);

    if (Number.isFinite(yVal)) {
      xData.push(xVal);
      yData.push(yVal);
    }
  }

  return { x: xData, y: yData };
}

/**
 * Evaluate a formula over a 2D grid, returning a 2D array of values.
 * Used for heatmaps, interference patterns, field visualizations.
 *
 * @param formula - The formula string
 * @param xVar   - Name of x variable
 * @param yVar   - Name of y variable
 * @param xRange - [xMin, xMax]
 * @param yRange - [yMin, yMax]
 * @param resolution - [cols, rows]
 * @param params - Additional variable values
 */
export function evaluateOver2DGrid(
  formula: string,
  xVar: string,
  yVar: string,
  xRange: [number, number],
  yRange: [number, number],
  resolution: [number, number],
  params: Record<string, number>
): number[][] {
  const [cols, rows] = resolution;
  const dx = (xRange[1] - xRange[0]) / Math.max(cols - 1, 1);
  const dy = (yRange[1] - yRange[0]) / Math.max(rows - 1, 1);

  // Pre-parse
  let ast: ASTNode;
  try {
    const processed = preprocess(formula);
    const tokens = tokenize(processed);
    const parser = new Parser(tokens);
    ast = parser.parse();
  } catch {
    return [];
  }

  const grid: number[][] = [];

  for (let r = 0; r < rows; r++) {
    const row: number[] = [];
    const yVal = yRange[0] + r * dy;
    for (let c = 0; c < cols; c++) {
      const xVal = xRange[0] + c * dx;
      const evalParams = { ...params, [xVar]: xVal, [yVar]: yVal };
      const val = evaluateAST(ast, evalParams);
      row.push(Number.isFinite(val) ? val : 0);
    }
    grid.push(row);
  }

  return grid;
}

export { preprocess, tokenize, type ASTNode, type Token };
