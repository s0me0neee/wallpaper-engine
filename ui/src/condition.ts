// The conditions under which a setting is shown: JavaScript, over `name.value` of the other settings. They come with the
// wallpapers, so they are read here rather than run; the 294 of a library need no more than this.

export type Value = string | number | boolean | null | undefined;

const TOKEN = /\s*(?:(\d+(?:\.\d+)?|\.\d+)|"([^"]*)"|'([^']*)'|(===|!==|==|!=|<=|>=|&&|\|\||[<>!().;-])|([\p{L}_$][\p{L}\p{N}_$]*))/uy;
const WORDS: Record<string, Value> = { true: true, false: false, null: null, undefined };

type Token = { kind: "literal"; value: Value } | { kind: "sign" | "name"; text: string };

function tokens(text: string): Token[] {
  const found: Token[] = [];
  let at = 0;
  const end = text.trimEnd().length;
  while (at < end) {
    TOKEN.lastIndex = at;
    const match = TOKEN.exec(text);
    if (!match) throw new SyntaxError(`cannot read ${text.slice(at)}`);
    at = TOKEN.lastIndex;
    const [, number, double, single, sign, name] = match;
    if (number !== undefined) found.push({ kind: "literal", value: Number(number) });
    else if (sign !== undefined) found.push({ kind: "sign", text: sign });
    else if (name !== undefined) found.push({ kind: "name", text: name });
    else found.push({ kind: "literal", value: double ?? single });
  }
  return found;
}

function evaluate(text: string, settings: ReadonlyMap<string, Value>): unknown {
  const list = tokens(text);
  let at = 0;
  const take = (...signs: string[]): string | null => {
    const token = list[at];
    if (token?.kind !== "sign" || !signs.includes(token.text)) return null;
    at += 1;
    return token.text;
  };

  // `live` is false in the half of an `&&` or `||` that does not count: names there need not exist.
  const either = (live: boolean): unknown => {
    let left = both(live);
    while (take("||")) {
      const right = both(live && !left);
      left = left || right;
    }
    return left;
  };
  const both = (live: boolean): unknown => {
    let left = equal(live);
    while (take("&&")) {
      const right = equal(live && Boolean(left));
      left = left && right;
    }
    return left;
  };
  const equal = (live: boolean): unknown => {
    let left = order(live);
    for (let sign = take("===", "!==", "==", "!="); sign; sign = take("===", "!==", "==", "!=")) {
      const right = order(live);
      // Loose on purpose: a choice may be "1" where the condition says 1.
      if (sign === "==") left = left == right;
      else if (sign === "!=") left = left != right;
      else left = sign === "===" ? left === right : left !== right;
    }
    return left;
  };
  const order = (live: boolean): unknown => {
    let left = unary(live);
    for (let sign = take("<", ">", "<=", ">="); sign; sign = take("<", ">", "<=", ">=")) {
      const [a, b] = [left as number, unary(live) as number];
      left = sign === "<" ? a < b : sign === ">" ? a > b : sign === "<=" ? a <= b : a >= b;
    }
    return left;
  };
  const unary = (live: boolean): unknown => {
    if (take("!")) return !unary(live);
    if (take("-")) return -Number(unary(live));
    if (take("(")) {
      const inner = either(live);
      if (!take(")")) throw new SyntaxError("a bracket is not closed");
      return inner;
    }
    const token = list[at];
    if (!token || token.kind === "sign") throw new SyntaxError("something is missing");
    at += 1;
    if (token.kind === "literal") return token.value;
    if (token.text in WORDS) return WORDS[token.text];
    const known = settings.has(token.text);
    if (!known && live) throw new ReferenceError(`${token.text} is not a setting`);
    if (!take(".")) return {};
    const member = list[at];
    at += 1;
    if (member?.kind !== "name") throw new SyntaxError("a name is missing");
    return member.text === "value" ? settings.get(token.text) : undefined;
  };

  const result = either(true);
  while (take(";"));
  if (at < list.length) throw new SyntaxError("there is more than one expression");
  return result;
}

// One that makes no sense hides nothing: better a setting too many than one nobody can reach.
export function holds(condition: string | undefined, settings: ReadonlyMap<string, Value>): boolean {
  if (!condition?.trim()) return true;
  try {
    return Boolean(evaluate(condition, settings));
  } catch {
    return true;
  }
}
