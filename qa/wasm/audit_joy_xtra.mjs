import fs from 'fs';
import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

globalThis.self = globalThis;
globalThis.postMessage = () => {};
globalThis.addEventListener = () => {};
globalThis.location = { href: pathToFileURL(__dirname + '/').href };

const SVG_MAX_BYTES = 650 * 1024;
const JOY_XTRA_FINE_PEN_HEXES = [
  '#000101', '#4E3629', '#707373', '#704A2B', '#AF7D58', '#963030', '#B24338', '#E6212E', '#FF0000',
  '#FF8772', '#F58F73', '#F9B6AD', '#ED7122', '#F2B31B', '#F3E39C', '#FFFF00', '#009483', '#6E933D',
  '#35B99F', '#56C271', '#9CC8B7', '#C8D783', '#00FF00', '#2C356D', '#0000FF', '#1F66B1', '#999EB3',
  '#20CBD4', '#C2DDE9', '#86339A', '#B08FC2',
];
const SKIP_NON_RENDERED_TAGS = new Set([
  'defs',
  'clippath',
  'mask',
  'symbol',
  'pattern',
  'marker',
  'lineargradient',
  'radialgradient',
  'filter',
  'title',
  'desc',
  'metadata',
  'style',
]);
const SHAPE_SVG_TAGS = new Set(['path', 'line', 'polyline', 'polygon', 'rect', 'circle', 'ellipse']);
const STRICT_NUM_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const NUM_LIST_RE = /[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g;
const MAX_USE_DEPTH = 16;
const CSS_COMMENT_OR_STR_RE = /"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:\/\*[\s\S]*?(?:\*\/|$))+/g;
const CSS_IMPORTANT_RE = /\s*!\s*important\s*$/i;
const CSS_IDENT_RE = /^[a-zA-Z_][a-zA-Z0-9_-]*$/;
const XML_NAMED_ENTITIES = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
};
const XML_ENTITY_RE = /&(?:#(\d+)|#[xX]([0-9a-fA-F]+)|([a-zA-Z]+));/g;

function decodeXmlEntities(str) {
  if (!str || !str.includes('&')) return str || '';
  return str.replace(XML_ENTITY_RE, (match, dec, hex, named) => {
    if (dec !== undefined) {
      const cp = Number.parseInt(dec, 10);
      if (Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff)) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return match;
        }
      }
      return match;
    }
    if (hex !== undefined) {
      const cp = Number.parseInt(hex, 16);
      if (Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff)) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return match;
        }
      }
      return match;
    }
    const repl = XML_NAMED_ENTITIES[named];
    return repl !== undefined ? repl : match;
  });
}

function isCssIdentChar(ch) {
  if (!ch) return false;
  const code = ch.charCodeAt(0);
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    ch === '_' ||
    ch === '-' ||
    code >= 0x80
  );
}

function isCssHexDigit(ch) {
  if (!ch) return false;
  const code = ch.charCodeAt(0);
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 70) || (code >= 97 && code <= 102);
}

function isCssWs(ch) {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || ch === '\f';
}

function advanceCssEscape(s, pos) {
  const n = s.length;
  if (pos >= n || s[pos] !== '\\') return pos + 1;
  let p = pos + 1;
  if (p >= n) return n;
  if (isCssHexDigit(s[p])) {
    const hexEnd = Math.min(n, p + 6);
    while (p < hexEnd && isCssHexDigit(s[p])) p++;
    if (p < n) {
      if (s[p] === '\r' && p + 1 < n && s[p + 1] === '\n') p += 2;
      else if (isCssWs(s[p])) p++;
    }
    return p;
  }
  if (s[p] === '\r' && p + 1 < n && s[p + 1] === '\n') return p + 2;
  return p + 1;
}

function unescapeCss(str, inString = false) {
  if (!str || !str.includes('\\')) return str || '';
  const n = str.length;
  let out = '';
  let i = 0;
  while (i < n) {
    const ch = str[i];
    if (ch !== '\\') {
      out += ch;
      i++;
      continue;
    }
    i++;
    if (i >= n) {
      out += '\uFFFD';
      break;
    }
    const next = str[i];
    if (next === '\r' || next === '\n' || next === '\f') {
      if (next === '\r' && i + 1 < n && str[i + 1] === '\n') i += 2;
      else i++;
      if (!inString) out += '\uFFFD';
      continue;
    }
    if (isCssHexDigit(next)) {
      const start = i;
      const hexEnd = Math.min(n, i + 6);
      while (i < hexEnd && isCssHexDigit(str[i])) i++;
      const cp = Number.parseInt(str.slice(start, i), 16);
      if (i < n) {
        if (str[i] === '\r' && i + 1 < n && str[i + 1] === '\n') i += 2;
        else if (isCssWs(str[i])) i++;
      }
      if (!Number.isFinite(cp) || cp <= 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
        out += '\uFFFD';
      } else {
        out += String.fromCodePoint(cp);
      }
      continue;
    }
    out += next;
    i++;
  }
  return out;
}

function splitCssTopLevel(text, sepChar) {
  const out = [];
  const n = text.length;
  let start = 0;
  let paren = 0;
  let bracket = 0;
  let quote = null;
  let i = 0;
  while (i < n) {
    const c = text[i];
    if (quote) {
      if (c === '\\') { i = advanceCssEscape(text, i); continue; }
      if (c === quote) quote = null;
      i++;
      continue;
    }
    if (c === '\\') { i = advanceCssEscape(text, i); continue; }
    if (c === '"' || c === "'") { quote = c; i++; continue; }
    if (c === '[') { bracket++; i++; continue; }
    if (c === ']') { bracket = Math.max(0, bracket - 1); i++; continue; }
    if (bracket === 0) {
      if (c === '(') { paren++; i++; continue; }
      if (c === ')') { paren = Math.max(0, paren - 1); i++; continue; }
    }
    if (c === sepChar && paren === 0 && bracket === 0) {
      out.push(text.slice(start, i));
      start = i + 1;
    }
    i++;
  }
  out.push(text.slice(start));
  return out;
}

function stripCssComments(cssText) {
  if (!cssText) return '';
  const src = String(cssText);
  const len = src.length;
  return src.replace(CSS_COMMENT_OR_STR_RE, (m, offset) => {
    if (!m.startsWith('/*')) return m;
    const prevCh = offset > 0 ? src[offset - 1] : '';
    const nextIdx = offset + m.length;
    const nextCh = nextIdx < len ? src[nextIdx] : '';
    if (
      (isCssIdentChar(prevCh) && (isCssIdentChar(nextCh) || nextCh === '\\')) ||
      ((prevCh === '#' || prevCh === '@') && (isCssIdentChar(nextCh) || nextCh === '\\')) ||
      (prevCh >= '0' && prevCh <= '9' && nextCh === '%')
    ) {
      return '\x00';
    }
    return '';
  });
}

function parseCssDecls(cssText) {
  const out = new Map();
  if (!cssText) return out;
  const clean = stripCssComments(cssText);
  for (const decl of splitCssTopLevel(clean, ';')) {
    let colon = -1;
    let q = null;
    let paren = 0;
    let bracket = 0;
    for (let i = 0; i < decl.length; ) {
      const c = decl[i];
      if (q) {
        if (c === '\\') { i = advanceCssEscape(decl, i); continue; }
        if (c === q) q = null;
        i++;
        continue;
      }
      if (c === '\\') { i = advanceCssEscape(decl, i); continue; }
      if (c === '"' || c === "'") { q = c; i++; continue; }
      if (c === '[') { bracket++; i++; continue; }
      if (c === ']') { bracket = Math.max(0, bracket - 1); i++; continue; }
      if (bracket === 0) {
        if (c === '(') { paren++; i++; continue; }
        if (c === ')') { paren = Math.max(0, paren - 1); i++; continue; }
      }
      if (c === ':' && paren === 0 && bracket === 0) {
        colon = i;
        break;
      }
      i++;
    }
    if (colon === -1) continue;
    const rawKey = decl.slice(0, colon).trim();
    if (!rawKey || rawKey.includes('\x00')) continue;
    const key = unescapeCss(rawKey, false).trim().toLowerCase();
    if (!key || key.includes('\x00')) continue;
    let rawVal = decl.slice(colon + 1).trim();
    let important = false;
    let bangIdx = -1;
    q = null;
    for (let j = 0; j < rawVal.length; ) {
      const c = rawVal[j];
      if (q) {
        if (c === '\\') { j = advanceCssEscape(rawVal, j); continue; }
        if (c === q) q = null;
        j++;
        continue;
      }
      if (c === '\\') { j = advanceCssEscape(rawVal, j); continue; }
      if (c === '"' || c === "'") { q = c; j++; continue; }
      if (c === '!') bangIdx = j;
      j++;
    }
    if (bangIdx !== -1) {
      const afterBang = rawVal.slice(bangIdx + 1).trim();
      if (!afterBang.includes('\x00') && unescapeCss(afterBang, false).toLowerCase() === 'important') {
        important = true;
        rawVal = rawVal.slice(0, bangIdx).trim();
      }
    }
    const val = unescapeCss(rawVal, false).replace(/\x00/g, ' ').trim().toLowerCase();
    if (!val) continue;
    const prev = out.get(key);
    if (!prev || important || !prev.important) {
      out.set(key, { val, important });
    }
  }
  return out;
}

function parseInlineStyle(styleStr) {
  const out = new Map();
  for (const [k, entry] of parseCssDecls(styleStr).entries()) {
    out.set(k, entry.val);
  }
  return out;
}

function cmpSpec(a, b) {
  for (let i = 0; i < 3; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function parseNthExpr(raw) {
  const s = (raw || '').trim().toLowerCase();
  if (!s) return null;
  if (s === 'odd') return { a: 2, b: 1 };
  if (s === 'even') return { a: 2, b: 0 };
  if (/^[+-]?\d+$/.test(s)) {
    return { a: 0, b: Number.parseInt(s, 10) };
  }
  const m = s.match(/^([+-]?\d*)n(?:[\s\x00]*([+-])[\s\x00]*(\d+))?$/);
  if (!m) return null;
  let a;
  if (m[1] === '' || m[1] === '+') a = 1;
  else if (m[1] === '-') a = -1;
  else a = Number.parseInt(m[1], 10);
  let b = 0;
  if (m[2] !== undefined) {
    const mag = Number.parseInt(m[3], 10);
    b = m[2] === '-' ? -mag : mag;
  }
  return { a, b };
}

function matchesNthExpr(index1, expr) {
  if (!Number.isInteger(index1) || index1 < 1 || !expr) return false;
  const { a, b } = expr;
  if (a === 0) return index1 === b;
  const diff = index1 - b;
  if (diff % a !== 0) return false;
  return (diff / a) >= 0;
}

function parseCssAttrSelector(body) {
  const m = body.length;
  let p = 0;
  while (p < m && isCssWs(body[p])) p++;
  if (p >= m) return null;
  const readAttrIdent = () => {
    const start = p;
    while (p < m) {
      const c = body[p];
      if (c === '\\') { p = advanceCssEscape(body, p); continue; }
      if (
        isCssWs(c) || c === '=' || c === '~' || c === '^' || c === '$' ||
        c === '*' || c === '|' || c === '\x00' || c === '"' || c === "'"
      ) {
        break;
      }
      p++;
    }
    return body.slice(start, p);
  };
  let ns = null;
  let rawName = '';
  if (body[p] === '*') {
    if (p + 1 < m && body[p + 1] === '|') {
      ns = '*';
      p += 2;
      rawName = readAttrIdent();
    } else {
      return null;
    }
  } else {
    rawName = readAttrIdent();
    if (p < m && body[p] === '|' && (p + 1 >= m || body[p + 1] !== '=')) {
      if (rawName) {
        if (rawName.includes('\x00')) return null;
        ns = unescapeCss(rawName, false).toLowerCase();
        if (!ns || ns.includes('\x00')) return null;
      }
      p++;
      rawName = readAttrIdent();
    }
  }
  if (!rawName || rawName.includes('\x00')) return null;
  const name = unescapeCss(rawName, false).toLowerCase();
  if (!name || name.includes('\x00')) return null;

  while (p < m && isCssWs(body[p])) p++;
  if (p >= m) {
    return { name, ns, op: null, val: null, ci: false };
  }
  let op = null;
  if (body[p] === '=') {
    op = '=';
    p++;
  } else if (
    (body[p] === '~' || body[p] === '|' || body[p] === '^' || body[p] === '$' || body[p] === '*') &&
    p + 1 < m && body[p + 1] === '='
  ) {
    op = body.slice(p, p + 2);
    p += 2;
  } else {
    return null;
  }
  while (p < m && isCssWs(body[p])) p++;
  if (p >= m) return null;

  let val = null;
  if (body[p] === '"' || body[p] === "'") {
    const q = body[p++];
    const vStart = p;
    while (p < m) {
      const c = body[p];
      if (c === '\\') { p = advanceCssEscape(body, p); continue; }
      if (c === q) break;
      p++;
    }
    if (p >= m || body[p] !== q) return null;
    val = unescapeCss(body.slice(vStart, p), true);
    p++;
  } else {
    const vStart = p;
    while (p < m) {
      const c = body[p];
      if (c === '\\') { p = advanceCssEscape(body, p); continue; }
      if (isCssWs(c) || c === '\x00' || c === '"' || c === "'") break;
      p++;
    }
    const rawVal = body.slice(vStart, p);
    if (!rawVal || rawVal.includes('\x00')) return null;
    val = unescapeCss(rawVal, false);
  }

  while (p < m && isCssWs(body[p])) p++;
  let ci = false;
  if (p < m) {
    const fStart = p;
    while (p < m) {
      const c = body[p];
      if (c === '\\') { p = advanceCssEscape(body, p); continue; }
      if (isCssWs(c) || c === '\x00') break;
      p++;
    }
    const rawFlag = body.slice(fStart, p);
    while (p < m && isCssWs(body[p])) p++;
    if (p < m || !rawFlag || rawFlag.includes('\x00')) return null;
    const flag = unescapeCss(rawFlag, false).toLowerCase();
    if (flag === 'i') ci = true;
    else if (flag === 's') ci = false;
    else return null;
  }
  return { name, ns, op, val, ci };
}

function splitNthOf(argStr) {
  const s = (argStr || '').trim();
  const n = s.length;
  let quote = null;
  let paren = 0;
  let bracket = 0;
  let i = 0;
  while (i < n) {
    const c = s[i];
    if (quote) {
      if (c === '\\') { i = advanceCssEscape(s, i); continue; }
      if (c === quote) quote = null;
      i++;
      continue;
    }
    if (c === '\\') {
      if (paren === 0 && bracket === 0 && i > 0 && isCssWs(s[i - 1])) {
        const kwStart = i;
        let k = i;
        while (k < n) {
          if (s[k] === '\\') { k = advanceCssEscape(s, k); continue; }
          if (isCssIdentChar(s[k])) { k++; continue; }
          break;
        }
        if (unescapeCss(s.slice(kwStart, k), false).toLowerCase() === 'of') {
          const rest = s.slice(k).trim();
          if (rest) return { exprStr: s.slice(0, kwStart).trim(), ofStr: rest };
        }
        i = k;
        continue;
      }
      i = advanceCssEscape(s, i);
      continue;
    }
    if (c === '"' || c === "'") { quote = c; i++; continue; }
    if (c === '[') { bracket++; i++; continue; }
    if (c === ']') { bracket = Math.max(0, bracket - 1); i++; continue; }
    if (bracket === 0) {
      if (c === '(') { paren++; i++; continue; }
      if (c === ')') { paren = Math.max(0, paren - 1); i++; continue; }
    }
    if (paren === 0 && bracket === 0 && i > 0 && isCssWs(s[i - 1]) && (c === 'o' || c === 'O')) {
      const kwStart = i;
      let k = i;
      while (k < n) {
        if (s[k] === '\\') { k = advanceCssEscape(s, k); continue; }
        if (isCssIdentChar(s[k])) { k++; continue; }
        break;
      }
      if (unescapeCss(s.slice(kwStart, k), false).toLowerCase() === 'of') {
        const rest = s.slice(k).trim();
        if (rest) return { exprStr: s.slice(0, kwStart).trim(), ofStr: rest };
      }
      i = k;
      continue;
    }
    i++;
  }
  return { exprStr: s, ofStr: null };
}

function parseCompoundSelector(raw, depth = 0) {
  let s = raw.trim();
  if (!s) return null;
  let tag = null;
  const ids = [];
  const classes = [];
  const attrs = [];
  const pseudos = [];
  let spec0 = 0;
  let spec1 = 0;
  let spec2 = 0;
  let pos = 0;
  const n = s.length;
  const readTypeIdent = () => {
    const start = pos;
    while (pos < n) {
      if (s[pos] === '\\') { pos = advanceCssEscape(s, pos); continue; }
      if (isCssIdentChar(s[pos])) { pos++; continue; }
      break;
    }
    return s.slice(start, pos);
  };
  // Optional leading element tag or universal '*' (allowing optional namespace prefix ns|tag and CSS escapes)
  if (pos < n && (s[pos] === '*' || s[pos] === '\\' || /[a-zA-Z_]/.test(s[pos]) || s.charCodeAt(pos) >= 0x80)) {
    if (s[pos] === '*') {
      pos++;
      if (pos < n && s[pos] === '|') {
        pos++;
        if (pos < n && s[pos] === '*') {
          pos++;
          tag = '*';
        } else {
          const rawT = readTypeIdent();
          tag = rawT ? unescapeCss(rawT, false).toLowerCase() : null;
        }
      } else {
        tag = '*';
      }
    } else {
      const firstRaw = readTypeIdent();
      if (pos < n && s[pos] === '|') {
        pos++;
        if (pos < n && s[pos] === '*') {
          pos++;
          tag = '*';
        } else {
          const rawT = readTypeIdent();
          tag = rawT ? unescapeCss(rawT, false).toLowerCase() : null;
        }
      } else {
        tag = firstRaw ? unescapeCss(firstRaw, false).toLowerCase() : null;
      }
    }
  }
  while (pos < n) {
    const ch = s[pos];
    if (ch === '#' || ch === '.') {
      pos++;
      const start = pos;
      while (pos < n) {
        if (s[pos] === '\\') { pos = advanceCssEscape(s, pos); continue; }
        if (/[\s#.[\]:>+~,\x00]/.test(s[pos])) break;
        pos++;
      }
      const rawIdent = s.slice(start, pos);
      if (!rawIdent) return null;
      const ident = unescapeCss(rawIdent, false);
      if (!ident) return null;
      if (ch === '#') {
        ids.push(ident);
        spec0++;
      } else {
        classes.push(ident);
        spec1++;
      }
    } else if (ch === '[') {
      let end = pos + 1;
      let q = null;
      while (end < n) {
        const c = s[end];
        if (q) {
          if (c === '\\') { end = advanceCssEscape(s, end); continue; }
          if (c === q) q = null;
          end++;
          continue;
        }
        if (c === '\\') { end = advanceCssEscape(s, end); continue; }
        if (c === '"' || c === "'") { q = c; end++; continue; }
        if (c === ']') break;
        end++;
      }
      if (end >= n || s[end] !== ']') return null;
      const body = s.slice(pos + 1, end).trim();
      const parsedAttr = parseCssAttrSelector(body);
      if (!parsedAttr) return null;
      attrs.push(parsedAttr);
      spec1++;
      pos = end + 1;
    } else if (ch === ':') {
      if (pos + 1 < n && s[pos + 1] === ':') return null;
      pos++;
      const pStart = pos;
      while (pos < n) {
        if (s[pos] === '\\') { pos = advanceCssEscape(s, pos); continue; }
        if (isCssIdentChar(s[pos])) { pos++; continue; }
        break;
      }
      const rawPname = s.slice(pStart, pos);
      if (!rawPname) return null;
      const pname = unescapeCss(rawPname, false).toLowerCase();
      if (!pname) return null;
      let argStr = null;
      if (pos < n && s[pos] === '(') {
        pos++;
        const aStart = pos;
        let pDepth = 1;
        let bDepth = 0;
        let quote = null;
        while (pos < n && pDepth > 0) {
          const c = s[pos];
          if (quote) {
            if (c === '\\') { pos = advanceCssEscape(s, pos); continue; }
            if (c === quote) quote = null;
            pos++;
            continue;
          }
          if (c === '\\') { pos = advanceCssEscape(s, pos); continue; }
          if (c === '"' || c === "'") { quote = c; pos++; continue; }
          if (c === '[') { bDepth++; pos++; continue; }
          if (c === ']') { bDepth = Math.max(0, bDepth - 1); pos++; continue; }
          if (bDepth === 0) {
            if (c === '(') pDepth++;
            else if (c === ')') pDepth--;
          }
          pos++;
        }
        if (pDepth !== 0) return null;
        argStr = s.slice(aStart, pos - 1);
      }
      if (
        pname === 'first-child' ||
        pname === 'last-child' ||
        pname === 'only-child' ||
        pname === 'first-of-type' ||
        pname === 'last-of-type' ||
        pname === 'only-of-type' ||
        pname === 'root' ||
        pname === 'empty'
      ) {
        if (argStr !== null) return null;
        pseudos.push({ name: pname });
        spec1++;
      } else if (pname === 'nth-child' || pname === 'nth-last-child') {
        if (argStr === null) return null;
        const { exprStr, ofStr } = splitNthOf(argStr);
        const expr = parseNthExpr(unescapeCss(exprStr, false));
        if (!expr) return null;
        let ofSelectors = null;
        if (ofStr !== null) {
          if (depth >= 8) return null;
          const subRaw = splitCssSelectorList(ofStr);
          const subParsed = [];
          let maxSubSpec = [0, 0, 0];
          for (const sr of subRaw) {
            const ps = parseComplexSelector(sr, depth + 1);
            if (!ps) return null;
            subParsed.push(ps);
            if (cmpSpec(ps.spec, maxSubSpec) > 0) maxSubSpec = ps.spec;
          }
          if (subParsed.length === 0) return null;
          ofSelectors = subParsed;
          spec0 += maxSubSpec[0];
          spec1 += maxSubSpec[1];
          spec2 += maxSubSpec[2];
        }
        pseudos.push({ name: pname, expr, ofSelectors });
        spec1++;
      } else if (pname === 'nth-of-type' || pname === 'nth-last-of-type') {
        if (argStr === null) return null;
        const expr = parseNthExpr(unescapeCss(argStr, false));
        if (!expr) return null;
        pseudos.push({ name: pname, expr });
        spec1++;
      } else if (pname === 'not' || pname === 'is' || pname === 'where') {
        if (argStr === null || depth >= 8) return null;
        const isForgiving = pname === 'is' || pname === 'where';
        const subRaw = splitCssSelectorList(argStr);
        const subParsed = [];
        let maxSubSpec = [0, 0, 0];
        for (const sr of subRaw) {
          const ps = parseComplexSelector(sr, depth + 1);
          if (!ps) {
            if (isForgiving) continue;
            return null;
          }
          subParsed.push(ps);
          if (cmpSpec(ps.spec, maxSubSpec) > 0) maxSubSpec = ps.spec;
        }
        if (!isForgiving && subParsed.length === 0) return null;
        pseudos.push({ name: pname, selectors: subParsed });
        if (pname !== 'where') {
          spec0 += maxSubSpec[0];
          spec1 += maxSubSpec[1];
          spec2 += maxSubSpec[2];
        }
      } else {
        return null;
      }
    } else {
      return null;
    }
  }
  if (!tag && ids.length === 0 && classes.length === 0 && attrs.length === 0 && pseudos.length === 0) return null;
  if (tag && tag !== '*') spec2++;
  return {
    tag,
    ids,
    classes,
    attrs,
    pseudos,
    spec: [spec0, spec1, spec2],
  };
}

function parseComplexSelector(rawSel, depth = 0) {
  const s = rawSel.trim();
  if (!s) return null;
  // Split into compound tokens and combinators (' ', '>', '+', '~')
  const parts = [];
  let pos = 0;
  const n = s.length;
  let pendingComb = null;
  while (pos < n) {
    while (pos < n && /\s/.test(s[pos])) pos++;
    if (pos >= n) break;
    if (s[pos] === '>' || s[pos] === '+' || s[pos] === '~') {
      if (parts.length === 0 || pendingComb !== null) return null;
      pendingComb = s[pos];
      pos++;
      continue;
    }
    const start = pos;
    let inBracket = 0;
    let inParen = 0;
    let quote = null;
    while (pos < n) {
      const c = s[pos];
      if (quote) {
        if (c === '\\') { pos = advanceCssEscape(s, pos); continue; }
        if (c === quote) quote = null;
        pos++;
        continue;
      }
      if (c === '\\') { pos = advanceCssEscape(s, pos); continue; }
      if (c === '"' || c === "'") { quote = c; pos++; continue; }
      if (c === '[') { inBracket++; pos++; continue; }
      if (c === ']') { inBracket = Math.max(0, inBracket - 1); pos++; continue; }
      if (inBracket === 0) {
        if (c === '(') { inParen++; pos++; continue; }
        if (c === ')') { inParen = Math.max(0, inParen - 1); pos++; continue; }
      }
      if (inBracket === 0 && inParen === 0 && (/[\s>+~]/.test(c))) break;
      pos++;
    }
    const comp = parseCompoundSelector(s.slice(start, pos), depth);
    if (!comp) return null;
    if (parts.length > 0) {
      parts.push({ comb: pendingComb || ' ', comp });
    } else {
      parts.push({ comb: null, comp });
    }
    pendingComb = null;
  }
  if (parts.length === 0 || pendingComb !== null) return null;
  const spec = [0, 0, 0];
  for (const p of parts) {
    spec[0] += p.comp.spec[0];
    spec[1] += p.comp.spec[1];
    spec[2] += p.comp.spec[2];
  }
  return { parts, spec };
}

function splitCssSelectorList(selText) {
  return splitCssTopLevel(selText, ',');
}

function createLayerNode() {
  return { children: new Map(), rank: 0 };
}

function parseLayerName(raw) {
  const s = (raw || '').trim();
  if (!s || s.includes('\x00')) return null;
  const segs = [];
  let start = 0;
  let i = 0;
  const n = s.length;
  while (i < n) {
    const c = s[i];
    if (c === '\\') {
      i = advanceCssEscape(s, i);
      continue;
    }
    if (isCssWs(c) || c === ',' || c === ';' || c === '{' || c === '}' || c === '(' || c === ')') {
      return null;
    }
    if (c === '.') {
      const rawSeg = s.slice(start, i);
      if (!rawSeg) return null;
      const seg = unescapeCss(rawSeg, false);
      if (!seg || seg.includes('\x00')) return null;
      segs.push(seg);
      i++;
      start = i;
      continue;
    }
    i++;
  }
  const lastRaw = s.slice(start);
  if (!lastRaw) return null;
  const lastSeg = unescapeCss(lastRaw, false);
  if (!lastSeg || lastSeg.includes('\x00')) return null;
  segs.push(lastSeg);
  return segs;
}

function registerLayerPath(baseNode, segments) {
  let cur = baseNode;
  for (const seg of segments) {
    let next = cur.children.get(seg);
    if (!next) {
      next = createLayerNode();
      cur.children.set(seg, next);
    }
    cur = next;
  }
  return cur;
}

function assignLayerRanks(rootNode) {
  let nextRank = 0;
  const dfs = (node) => {
    for (const child of node.children.values()) {
      dfs(child);
    }
    node.rank = nextRank++;
  };
  dfs(rootNode);
  return rootNode.rank;
}

function parseAtHeader(header) {
  const rest = header.slice(1);
  let i = 0;
  const n = rest.length;
  while (i < n) {
    const c = rest[i];
    if (c === '\\') {
      i = advanceCssEscape(rest, i);
      continue;
    }
    if (isCssWs(c) || c === '(' || c === '\x00') break;
    i++;
  }
  const atName = unescapeCss(rest.slice(0, i), false).toLowerCase();
  while (i < n && (isCssWs(rest[i]) || rest[i] === '\x00')) i++;
  const atArgs = rest.slice(i).trim();
  return { atName, atArgs };
}

function parseCssRulesFromText(cssText, outRules, orderRef, curLayerNode, anonRef) {
  const layerNode = curLayerNode || createLayerNode();
  const anonBox = anonRef || { next: 0 };
  const clean = stripCssComments(cssText);
  const n = clean.length;
  let pos = 0;
  while (pos < n) {
    while (pos < n && /[\s;]/.test(clean[pos])) pos++;
    if (pos >= n) break;
    const headerStart = pos;
    let quote = null;
    while (pos < n) {
      const c = clean[pos];
      if (quote) {
        if (c === '\\') { pos = advanceCssEscape(clean, pos); continue; }
        if (c === quote) quote = null;
        pos++;
        continue;
      }
      if (c === '\\') { pos = advanceCssEscape(clean, pos); continue; }
      if (c === '"' || c === "'") { quote = c; pos++; continue; }
      if (c === '{' || c === ';') break;
      pos++;
    }
    if (pos >= n) break;
    const header = clean.slice(headerStart, pos).trim();
    if (clean[pos] === ';') {
      if (header.startsWith('@')) {
        const { atName, atArgs } = parseAtHeader(header);
        if (atName === 'layer' && atArgs) {
          const items = splitCssTopLevel(atArgs, ',');
          const parsedPaths = [];
          let allValid = items.length > 0;
          for (const it of items) {
            const segs = parseLayerName(it);
            if (!segs) {
              allValid = false;
              break;
            }
            parsedPaths.push(segs);
          }
          if (allValid) {
            for (const segs of parsedPaths) {
              registerLayerPath(layerNode, segs);
            }
          }
        }
      }
      pos++;
      continue;
    }
    // Find matching closing '}'
    pos++;
    const bodyStart = pos;
    let depth = 1;
    quote = null;
    while (pos < n && depth > 0) {
      const c = clean[pos];
      if (quote) {
        if (c === '\\') { pos = advanceCssEscape(clean, pos); continue; }
        if (c === quote) quote = null;
        pos++;
        continue;
      }
      if (c === '\\') { pos = advanceCssEscape(clean, pos); continue; }
      if (c === '"' || c === "'") { quote = c; pos++; continue; }
      if (c === '{') depth++;
      else if (c === '}') depth--;
      pos++;
    }
    const body = clean.slice(bodyStart, Math.max(bodyStart, pos - 1));
    if (!header) continue;
    if (header.startsWith('@')) {
      const { atName, atArgs } = parseAtHeader(header);
      if (atName === 'media' || atName === 'supports') {
        parseCssRulesFromText(body, outRules, orderRef, layerNode, anonBox);
      } else if (atName === 'layer') {
        if (!atArgs) {
          const anonNode = createLayerNode();
          layerNode.children.set(`\x00anon_${anonBox.next++}`, anonNode);
          parseCssRulesFromText(body, outRules, orderRef, anonNode, anonBox);
        } else {
          const segs = parseLayerName(atArgs);
          if (segs) {
            const targetNode = registerLayerPath(layerNode, segs);
            parseCssRulesFromText(body, outRules, orderRef, targetNode, anonBox);
          }
        }
      }
      continue;
    }
    const decls = parseCssDecls(body);
    if (decls.size === 0) continue;
    for (const rawSel of splitCssSelectorList(header)) {
      const parsedSel = parseComplexSelector(rawSel);
      if (parsedSel) {
        outRules.push({
          order: orderRef.next++,
          spec: parsedSel.spec,
          parts: parsedSel.parts,
          decls,
          layerNode,
        });
      }
    }
  }
}

function parseSvgStylesheets(svgTreeOrText) {
  const rules = [];
  const orderRef = { next: 0 };
  const layerRoot = createLayerNode();
  const anonRef = { next: 0 };
  if (!svgTreeOrText) {
    rules.unlayeredRank = 0;
    return rules;
  }
  const tree = typeof svgTreeOrText === 'string' ? parseSvgTree(svgTreeOrText) : svgTreeOrText;
  const walk = (node) => {
    if (!node) return;
    if (node.tag === 'style') {
      const typeVal = (node.attrs?.get('type') ?? '').trim().split(';')[0].trim().toLowerCase();
      if (!typeVal || typeVal === 'text/css') {
        const body = node.textParts ? node.textParts.join('') : '';
        if (body) parseCssRulesFromText(body, rules, orderRef, layerRoot, anonRef);
      }
    }
    for (const ch of node.children || []) {
      walk(ch);
    }
  };
  walk(tree);
  rules.unlayeredRank = assignLayerRanks(layerRoot);
  return rules;
}

function matchesCompound(node, comp) {
  if (!node || !node.attrs || node.tag === '#document') return false;
  if (comp.tag && comp.tag !== '*' && node.tag !== comp.tag) return false;
  if (comp.ids.length > 0) {
    const nid = (node.attrs.get('id') ?? '').trim();
    for (const reqId of comp.ids) {
      if (nid !== reqId) return false;
    }
  }
  if (comp.classes.length > 0) {
    const clsRaw = node.attrs.get('class') ?? '';
    if (!clsRaw) return false;
    const clsSet = new Set(clsRaw.trim().split(/\s+/));
    for (const reqCls of comp.classes) {
      if (!clsSet.has(reqCls)) return false;
    }
  }
  if (comp.attrs.length > 0) {
    const matchAttrOp = (rawAv, op, rawTarget, ci) => {
      const av = ci ? rawAv.toLowerCase() : rawAv;
      const target = ci ? (rawTarget ?? '').toLowerCase() : (rawTarget ?? '');
      if (op === '=') return av === target;
      if (op === '~=') return Boolean(target) && !/\s/.test(target) && av.trim().split(/\s+/).includes(target);
      if (op === '^=') return Boolean(target) && av.startsWith(target);
      if (op === '$=') return Boolean(target) && av.endsWith(target);
      if (op === '*=') return Boolean(target) && av.includes(target);
      if (op === '|=') return av === target || av.startsWith(`${target}-`);
      return false;
    };
    for (const a of comp.attrs) {
      const vals = [];
      if (a.ns === null || a.ns === undefined) {
        if (!a.name.includes(':') && a.name !== 'xmlns' && node.attrs.has(a.name)) {
          vals.push(node.attrs.get(a.name) ?? '');
        }
      } else if (a.ns === '*') {
        for (const [k, v] of node.attrs.entries()) {
          if (k === 'xmlns' || k.startsWith('xmlns:')) continue;
          const localK = k.includes(':') ? k.slice(k.lastIndexOf(':') + 1) : k;
          if (localK === a.name) vals.push(v ?? '');
        }
      } else {
        const exactKey = `${a.ns}:${a.name}`;
        if (a.ns !== 'xmlns' && node.attrs.has(exactKey)) {
          vals.push(node.attrs.get(exactKey) ?? '');
        } else {
          for (const [k, v] of node.attrs.entries()) {
            if (!k.includes(':') || k.startsWith('xmlns:')) continue;
            const localK = k.slice(k.lastIndexOf(':') + 1);
            if (localK === a.name) vals.push(v ?? '');
          }
        }
      }
      if (vals.length === 0) return false;
      if (a.op !== null && !vals.some((rawAv) => matchAttrOp(rawAv, a.op, a.val, a.ci))) {
        return false;
      }
    }
  }
  if (comp.pseudos && comp.pseudos.length > 0) {
    const parent = node.parent;
    const hasElParent = Boolean(parent && parent.tag !== '#document');
    let typeStats = null;
    const getTypeStats = () => {
      if (typeStats !== null) return typeStats;
      if (!hasElParent) {
        typeStats = { idx: 0, total: 0 };
        return typeStats;
      }
      let idx = 0;
      let total = 0;
      for (const sib of parent.children) {
        if (sib.tag === node.tag) {
          total++;
          if (sib === node) idx = total;
        }
      }
      typeStats = { idx, total };
      return typeStats;
    };
    for (const p of comp.pseudos) {
      const pn = p.name;
      if (pn === 'first-child') {
        if (!hasElParent || node.childIndex !== 1) return false;
      } else if (pn === 'last-child') {
        if (!hasElParent || node.childIndex !== parent.children.length) return false;
      } else if (pn === 'only-child') {
        if (!hasElParent || parent.children.length !== 1) return false;
      } else if (pn === 'nth-child' || pn === 'nth-last-child') {
        if (!hasElParent) return false;
        if (p.ofSelectors) {
          let idx = 0;
          let total = 0;
          for (const sib of parent.children) {
            if (p.ofSelectors.some((sub) => matchesComplexSelector(sib, sub.parts))) {
              total++;
              if (sib === node) idx = total;
            }
          }
          if (idx === 0) return false;
          const pos1 = pn === 'nth-child' ? idx : (total - idx + 1);
          if (!matchesNthExpr(pos1, p.expr)) return false;
        } else {
          const pos1 = pn === 'nth-child' ? node.childIndex : (parent.children.length - node.childIndex + 1);
          if (!matchesNthExpr(pos1, p.expr)) return false;
        }
      } else if (pn === 'first-of-type') {
        if (!hasElParent || getTypeStats().idx !== 1) return false;
      } else if (pn === 'last-of-type') {
        const ts = getTypeStats();
        if (!hasElParent || ts.idx !== ts.total || ts.total === 0) return false;
      } else if (pn === 'only-of-type') {
        if (!hasElParent || getTypeStats().total !== 1) return false;
      } else if (pn === 'nth-of-type') {
        if (!hasElParent || !matchesNthExpr(getTypeStats().idx, p.expr)) return false;
      } else if (pn === 'nth-last-of-type') {
        const ts = getTypeStats();
        if (!hasElParent || !matchesNthExpr(ts.total - ts.idx + 1, p.expr)) return false;
      } else if (pn === 'root') {
        if (!parent || parent.tag !== '#document') return false;
      } else if (pn === 'empty') {
        if ((node.children && node.children.length > 0) || node.hasText) return false;
      } else if (pn === 'not') {
        for (const sub of p.selectors) {
          if (matchesComplexSelector(node, sub.parts)) return false;
        }
      } else if (pn === 'is' || pn === 'where') {
        if (!p.selectors.some((sub) => matchesComplexSelector(node, sub.parts))) return false;
      } else {
        return false;
      }
    }
  }
  return true;
}

function matchesComplexSelector(node, parts, partIdx = parts.length - 1) {
  if (!node || node.tag === '#document') return false;
  if (!matchesCompound(node, parts[partIdx].comp)) return false;
  if (partIdx === 0) return true;
  const comb = parts[partIdx].comb;
  if (comb === '>') {
    return matchesComplexSelector(node.parent, parts, partIdx - 1);
  }
  if (comb === '+') {
    if (!node.parent || node.parent.tag === '#document') return false;
    return matchesComplexSelector(node.prevSibling, parts, partIdx - 1);
  }
  if (comb === '~') {
    if (!node.parent || node.parent.tag === '#document') return false;
    let sib = node.prevSibling;
    while (sib) {
      if (matchesComplexSelector(sib, parts, partIdx - 1)) return true;
      sib = sib.prevSibling;
    }
    return false;
  }
  let anc = node.parent;
  while (anc && anc.tag !== '#document') {
    if (matchesComplexSelector(anc, parts, partIdx - 1)) return true;
    anc = anc.parent;
  }
  return false;
}

const RESOLVED_CSS_PROPS = new Set([
  'display',
  'visibility',
  'opacity',
  'fill',
  'fill-opacity',
  'stroke',
  'stroke-opacity',
  'stroke-width',
  'color',
]);

const DEFAULT_SVG_PAINT = Object.freeze({
  fill: 'black',
  'fill-opacity': '1',
  stroke: 'none',
  'stroke-opacity': '1',
  'stroke-width': '1',
  color: 'black',
});

const ZERO_PAINT_FUNC_RE = /^(rgba?|hsla?|hwb|lab|lch|oklab|oklch|color)\((.*)\)$/;
const STROKE_WIDTH_LEN_RE = /^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:px|pt|mm|cm|in|pc|q|em|rem|ex|ch|vw|vh|vmin|vmax|%)?$/;

function cmpCssPrio(a, b) {
  for (let i = 0; i < 7; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function isZeroOpacity(rawVal) {
  if (!rawVal) return false;
  let s = String(rawVal).trim().toLowerCase();
  if (s.endsWith('%')) {
    s = s.slice(0, -1);
    if (!s || /\s$/.test(s)) return false;
  }
  if (!STRICT_NUM_RE.test(s)) return false;
  const num = Number(s);
  return Number.isFinite(num) && num <= 0;
}

function isZeroPaintColor(rawColor, inheritedColor = 'black', depth = 0) {
  if (!rawColor) return false;
  const s = String(rawColor).trim().toLowerCase();
  if (!s) return false;
  if (s === 'none' || s === 'transparent') return true;
  if (s === 'currentcolor') {
    if (depth >= 2) return false;
    return isZeroPaintColor(inheritedColor || 'black', 'black', depth + 1);
  }
  if (/^#[0-9a-f]{4}$/.test(s)) return s[4] === '0';
  if (/^#[0-9a-f]{8}$/.test(s)) return s.slice(7, 9) === '00';
  const fm = s.match(ZERO_PAINT_FUNC_RE);
  if (fm) {
    const fn = fm[1];
    const inner = fm[2].trim();
    if (inner.includes('/')) {
      const parts = inner.split('/');
      return isZeroOpacity(parts[parts.length - 1].trim());
    }
    if (fn === 'rgba' || fn === 'rgb' || fn === 'hsla' || fn === 'hsl') {
      const parts = inner.split(',');
      if (parts.length === 4) return isZeroOpacity(parts[3].trim());
    }
  }
  return false;
}

function isZeroStrokeWidth(rawWidth) {
  if (!rawWidth) return false;
  const s = String(rawWidth).trim().toLowerCase();
  const m = s.match(STROKE_WIDTH_LEN_RE);
  if (!m) return false;
  const num = Number(m[1]);
  return Number.isFinite(num) && num <= 0;
}

function resolveNodeCss(node, cssRules = []) {
  if (!node || !node.attrs) return new Map();
  if (node._resolvedCss && node._resolvedCssRules === cssRules) return node._resolvedCss;
  const best = new Map();
  const maxLayerRank = Number.isFinite(cssRules?.unlayeredRank) ? cssRules.unlayeredRank : 0;
  const consider = (prop, val, prio) => {
    const prev = best.get(prop);
    if (!prev || cmpCssPrio(prio, prev.prio) >= 0) {
      best.set(prop, { val, prio });
    }
  };
  for (const prop of RESOLVED_CSS_PROPS) {
    const attrVal = (node.attrs.get(prop) ?? '').trim().toLowerCase();
    if (attrVal) consider(prop, attrVal, [-1, 0, 0, 0, 0, 0, -1]);
  }
  if (cssRules && cssRules.length > 0) {
    for (const rule of cssRules) {
      if (!matchesComplexSelector(node, rule.parts)) continue;
      const rank = rule.layerNode ? rule.layerNode.rank : maxLayerRank;
      for (const [prop, entry] of rule.decls.entries()) {
        if (!RESOLVED_CSS_PROPS.has(prop)) continue;
        const prio = entry.important
          ? [1, -rank, 0, rule.spec[0], rule.spec[1], rule.spec[2], rule.order]
          : [0, rank, 0, rule.spec[0], rule.spec[1], rule.spec[2], rule.order];
        consider(prop, entry.val, prio);
      }
    }
  }
  const inlineDecls = parseCssDecls(node.attrs.get('style'));
  for (const [prop, entry] of inlineDecls.entries()) {
    if (!RESOLVED_CSS_PROPS.has(prop)) continue;
    const prio = entry.important
      ? [1, 1, 1, 0, 0, 0, 0]
      : [0, maxLayerRank + 1, 1, 0, 0, 0, 0];
    consider(prop, entry.val, prio);
  }
  const out = new Map();
  for (const [k, v] of best.entries()) out.set(k, v.val);
  node._resolvedCss = out;
  node._resolvedCssRules = cssRules;
  return out;
}

function resolveNodePaint(node, parentPaint, cssRules = []) {
  const base = parentPaint || DEFAULT_SVG_PAINT;
  const css = resolveNodeCss(node, cssRules);
  const next = { ...base };
  for (const prop of ['color', 'fill', 'fill-opacity', 'stroke', 'stroke-opacity', 'stroke-width']) {
    const v = css.get(prop);
    if (!v || v === 'inherit' || v === 'unset') continue;
    next[prop] = v === 'initial' ? DEFAULT_SVG_PAINT[prop] : v;
  }
  return next;
}

function hasVisibleFill(paint) {
  return !isZeroPaintColor(paint.fill, paint.color) && !isZeroOpacity(paint['fill-opacity']);
}

function hasVisibleStroke(paint) {
  return (
    !isZeroPaintColor(paint.stroke, paint.color) &&
    !isZeroOpacity(paint['stroke-opacity']) &&
    !isZeroStrokeWidth(paint['stroke-width'])
  );
}

function isZeroPaintCut(paint) {
  return !hasVisibleFill(paint) && !hasVisibleStroke(paint);
}

function isZeroPaintPen(paint) {
  return !hasVisibleStroke(paint);
}

function isNodeHidden(node, cssRules = []) {
  if (!node || !node.attrs) return false;
  const css = resolveNodeCss(node, cssRules);
  if (css.get('display') === 'none') return true;
  const vis = css.get('visibility');
  if (vis === 'hidden' || vis === 'collapse') return true;
  return isZeroOpacity(css.get('opacity'));
}

function getUseHref(node) {
  if (!node || !node.attrs) return '';
  if (node.attrs.has('href')) return (node.attrs.get('href') ?? '').trim();
  for (const [k, v] of node.attrs.entries()) {
    const localK = k.split(':').pop().toLowerCase();
    if (localK === 'href' && v) return v.trim();
  }
  return '';
}

function fmtSvgNum(val) {
  if (!Number.isFinite(val) || Math.abs(val) < 1e-12) return '0';
  const s = val.toFixed(6).replace(/\.?0+$/, '');
  return s === '' || s === '-0' ? '0' : s;
}

function skipXmlDeclaration(svgText, pos) {
  const len = svgText.length;
  let p = pos + 2;
  let quote = null;
  let bracketDepth = 0;
  while (p < len) {
    const ch = svgText[p];
    if (quote) {
      if (ch === quote) quote = null;
      p++;
      continue;
    }
    if (bracketDepth > 0 && svgText.startsWith('<!--', p)) {
      const cEnd = svgText.indexOf('-->', p + 4);
      p = cEnd === -1 ? len : cEnd + 3;
      continue;
    }
    if (bracketDepth > 0 && svgText.startsWith('<?', p)) {
      const pEnd = svgText.indexOf('?>', p + 2);
      p = pEnd === -1 ? len : pEnd + 2;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      p++;
      continue;
    }
    if (ch === '[') {
      bracketDepth++;
      p++;
      continue;
    }
    if (ch === ']') {
      bracketDepth = Math.max(0, bracketDepth - 1);
      p++;
      continue;
    }
    if (ch === '>' && bracketDepth === 0) {
      p++;
      break;
    }
    p++;
  }
  return p;
}

function parseSvgTree(svgText) {
  const doc = {
    tag: '#document',
    attrs: new Map(),
    children: [],
    parent: null,
    prevSibling: null,
    childIndex: 0,
    hasText: false,
    textParts: null,
  };
  if (!svgText) return doc;
  const stack = [doc];
  const styleStack = [];
  const len = svgText.length;
  let pos = 0;

  const recordText = (rawText, decodeEntities) => {
    if (!rawText) return;
    const top = stack[stack.length - 1];
    if (top && top.tag !== '#document') {
      top.hasText = true;
    }
    if (styleStack.length > 0) {
      const styleNode = styleStack[styleStack.length - 1];
      styleNode.textParts.push(decodeEntities ? decodeXmlEntities(rawText) : rawText);
    }
  };

  while (pos < len) {
    const lt = svgText.indexOf('<', pos);
    if (lt === -1) {
      recordText(svgText.slice(pos), true);
      break;
    }
    if (lt > pos) {
      recordText(svgText.slice(pos, lt), true);
      pos = lt;
    }
    if (svgText.startsWith('<!--', pos)) {
      const end = svgText.indexOf('-->', pos + 4);
      pos = end === -1 ? len : end + 3;
      continue;
    }
    if (svgText.startsWith('<![CDATA[', pos)) {
      const end = svgText.indexOf(']]>', pos + 9);
      const cdata = end === -1 ? svgText.slice(pos + 9) : svgText.slice(pos + 9, end);
      recordText(cdata, false);
      pos = end === -1 ? len : end + 3;
      continue;
    }
    if (svgText.startsWith('<?', pos)) {
      const end = svgText.indexOf('?>', pos + 2);
      pos = end === -1 ? len : end + 2;
      continue;
    }
    if (svgText.startsWith('<!', pos)) {
      pos = skipXmlDeclaration(svgText, pos);
      continue;
    }
    if (svgText[pos + 1] === '/') {
      let p = pos + 2;
      const nameStart = p;
      while (p < len && /[a-zA-Z0-9:._-]/.test(svgText[p])) p++;
      const rawTag = svgText.slice(nameStart, p);
      const gt = svgText.indexOf('>', p);
      if (rawTag && /^[a-zA-Z_]/.test(rawTag) && gt !== -1 && /^\s*$/.test(svgText.slice(p, gt))) {
        const tag = rawTag.split(':').pop().toLowerCase();
        for (let i = stack.length - 1; i >= 1; i--) {
          if (stack[i].tag === tag) {
            for (let j = stack.length - 1; j >= i; j--) {
              if (styleStack.length > 0 && styleStack[styleStack.length - 1] === stack[j]) {
                styleStack.pop();
              }
            }
            stack.length = i;
            break;
          }
        }
        pos = gt + 1;
        continue;
      }
    }
    let p = pos + 1;
    if (p < len && /[a-zA-Z_]/.test(svgText[p])) {
      const nameStart = p;
      while (p < len && /[a-zA-Z0-9:._-]/.test(svgText[p])) p++;
      const rawTag = svgText.slice(nameStart, p);
      if (p < len && /[\s/>]/.test(svgText[p])) {
        const attrStart = p;
        let quote = null;
        while (p < len) {
          const ch = svgText[p];
          if (quote) {
            if (ch === quote) quote = null;
            p++;
            continue;
          }
          if (ch === '"' || ch === "'") {
            quote = ch;
            p++;
            continue;
          }
          if (ch === '>') break;
          p++;
        }
        if (p < len && svgText[p] === '>') {
          const attrStr = svgText.slice(attrStart, p);
          const selfClose = /\/\s*$/.test(attrStr);
          const tag = rawTag.split(':').pop().toLowerCase();
          const parent = stack[stack.length - 1];
          const prevSibling = parent.children.length > 0 ? parent.children[parent.children.length - 1] : null;
          const node = {
            tag,
            attrs: parseXmlAttrs(attrStr),
            children: [],
            parent,
            prevSibling,
            childIndex: parent.children.length + 1,
            hasText: false,
            textParts: tag === 'style' ? [] : null,
          };
          parent.children.push(node);
          if (!selfClose) {
            stack.push(node);
            if (tag === 'style') styleStack.push(node);
          }
          pos = p + 1;
          continue;
        }
      }
    }
    recordText('<', false);
    pos++;
  }
  return doc;
}

function buildIdMap(treeNode, out = new Map()) {
  const nid = (treeNode.attrs?.get('id') ?? '').trim();
  if (nid && !out.has(nid)) out.set(nid, treeNode);
  for (const ch of treeNode.children || []) {
    buildIdMap(ch, out);
  }
  return out;
}

function shapeNodeToPathD(node) {
  const tag = node.tag;
  const attrs = node.attrs;
  if (tag === 'path') {
    return (attrs.get('d') ?? '').trim();
  }
  if (tag === 'line') {
    const x1 = parseSvgLengthPt(attrs.get('x1'));
    const y1 = parseSvgLengthPt(attrs.get('y1'));
    const x2 = parseSvgLengthPt(attrs.get('x2'));
    const y2 = parseSvgLengthPt(attrs.get('y2'));
    if (x1 === x2 && y1 === y2) return '';
    return `M ${fmtSvgNum(x1)} ${fmtSvgNum(y1)} L ${fmtSvgNum(x2)} ${fmtSvgNum(y2)}`;
  }
  if (tag === 'polyline' || tag === 'polygon') {
    const rawPts = attrs.get('points') ?? '';
    const nums = (rawPts.match(NUM_LIST_RE) || []).map(Number).filter(Number.isFinite);
    const nPts = Math.floor(nums.length / 2);
    if (nPts < 2) return '';
    const parts = [`M ${fmtSvgNum(nums[0])} ${fmtSvgNum(nums[1])}`];
    for (let i = 1; i < nPts; i++) {
      parts.push(`L ${fmtSvgNum(nums[2 * i])} ${fmtSvgNum(nums[2 * i + 1])}`);
    }
    if (tag === 'polygon') parts.push('Z');
    return parts.join(' ');
  }
  if (tag === 'rect') {
    const x = parseSvgLengthPt(attrs.get('x'));
    const y = parseSvgLengthPt(attrs.get('y'));
    const w = parseSvgLengthPt(attrs.get('width'));
    const h = parseSvgLengthPt(attrs.get('height'));
    if (w <= 0 || h <= 0) return '';
    const rawRx = attrs.get('rx');
    const rawRy = attrs.get('ry');
    let rx = (rawRx !== undefined && rawRx.trim() !== '') ? parseSvgLengthPt(rawRx) : null;
    let ry = (rawRy !== undefined && rawRy.trim() !== '') ? parseSvgLengthPt(rawRy) : null;
    if (rx === null && ry === null) {
      rx = 0;
      ry = 0;
    } else if (rx === null) {
      ry = Math.max(0, ry);
      rx = ry;
    } else if (ry === null) {
      rx = Math.max(0, rx);
      ry = rx;
    } else {
      rx = Math.max(0, rx);
      ry = Math.max(0, ry);
    }
    rx = Math.min(rx, 0.5 * w);
    ry = Math.min(ry, 0.5 * h);
    if (rx <= 1e-9 || ry <= 1e-9) {
      return (
        `M ${fmtSvgNum(x)} ${fmtSvgNum(y)} ` +
        `L ${fmtSvgNum(x + w)} ${fmtSvgNum(y)} ` +
        `L ${fmtSvgNum(x + w)} ${fmtSvgNum(y + h)} ` +
        `L ${fmtSvgNum(x)} ${fmtSvgNum(y + h)} Z`
      );
    }
    const parts = [`M ${fmtSvgNum(x + rx)} ${fmtSvgNum(y)}`];
    if (w - 2 * rx > 1e-9) parts.push(`L ${fmtSvgNum(x + w - rx)} ${fmtSvgNum(y)}`);
    parts.push(`A ${fmtSvgNum(rx)} ${fmtSvgNum(ry)} 0 0 1 ${fmtSvgNum(x + w)} ${fmtSvgNum(y + ry)}`);
    if (h - 2 * ry > 1e-9) parts.push(`L ${fmtSvgNum(x + w)} ${fmtSvgNum(y + h - ry)}`);
    parts.push(`A ${fmtSvgNum(rx)} ${fmtSvgNum(ry)} 0 0 1 ${fmtSvgNum(x + w - rx)} ${fmtSvgNum(y + h)}`);
    if (w - 2 * rx > 1e-9) parts.push(`L ${fmtSvgNum(x + rx)} ${fmtSvgNum(y + h)}`);
    parts.push(`A ${fmtSvgNum(rx)} ${fmtSvgNum(ry)} 0 0 1 ${fmtSvgNum(x)} ${fmtSvgNum(y + h - ry)}`);
    if (h - 2 * ry > 1e-9) parts.push(`L ${fmtSvgNum(x)} ${fmtSvgNum(y + ry)}`);
    parts.push(`A ${fmtSvgNum(rx)} ${fmtSvgNum(ry)} 0 0 1 ${fmtSvgNum(x + rx)} ${fmtSvgNum(y)}`);
    parts.push('Z');
    return parts.join(' ');
  }
  if (tag === 'circle') {
    const cx = parseSvgLengthPt(attrs.get('cx'));
    const cy = parseSvgLengthPt(attrs.get('cy'));
    const r = parseSvgLengthPt(attrs.get('r'));
    if (r <= 0) return '';
    return (
      `M ${fmtSvgNum(cx + r)} ${fmtSvgNum(cy)} ` +
      `A ${fmtSvgNum(r)} ${fmtSvgNum(r)} 0 1 0 ${fmtSvgNum(cx - r)} ${fmtSvgNum(cy)} ` +
      `A ${fmtSvgNum(r)} ${fmtSvgNum(r)} 0 1 0 ${fmtSvgNum(cx + r)} ${fmtSvgNum(cy)} Z`
    );
  }
  if (tag === 'ellipse') {
    const cx = parseSvgLengthPt(attrs.get('cx'));
    const cy = parseSvgLengthPt(attrs.get('cy'));
    const rx = parseSvgLengthPt(attrs.get('rx'));
    const ry = parseSvgLengthPt(attrs.get('ry'));
    if (rx <= 0 || ry <= 0) return '';
    return (
      `M ${fmtSvgNum(cx + rx)} ${fmtSvgNum(cy)} ` +
      `A ${fmtSvgNum(rx)} ${fmtSvgNum(ry)} 0 1 0 ${fmtSvgNum(cx - rx)} ${fmtSvgNum(cy)} ` +
      `A ${fmtSvgNum(rx)} ${fmtSvgNum(ry)} 0 1 0 ${fmtSvgNum(cx + rx)} ${fmtSvgNum(cy)} Z`
    );
  }
  return '';
}

function parseStrictFiniteNumber(raw) {
  if (typeof raw !== 'string') return NaN;
  const trimmed = raw.trim();
  if (!trimmed || !STRICT_NUM_RE.test(trimmed)) return NaN;
  const val = Number(trimmed);
  return Number.isFinite(val) ? val : NaN;
}

function parseXmlAttrs(attrStr) {
  const attrs = new Map();
  if (!attrStr) return attrs;
  const len = attrStr.length;
  let pos = 0;
  while (pos < len) {
    while (pos < len && /\s/.test(attrStr[pos])) pos++;
    if (pos >= len) break;
    if (attrStr[pos] === '/') {
      pos++;
      continue;
    }
    const nameStart = pos;
    while (pos < len && !/[\s=\/>"']/.test(attrStr[pos])) pos++;
    const name = attrStr.slice(nameStart, pos);
    if (!name) {
      pos++;
      continue;
    }
    while (pos < len && /\s/.test(attrStr[pos])) pos++;
    let val = '';
    if (pos < len && attrStr[pos] === '=') {
      pos++;
      while (pos < len && /\s/.test(attrStr[pos])) pos++;
      if (pos < len && (attrStr[pos] === '"' || attrStr[pos] === "'")) {
        const quote = attrStr[pos++];
        const valStart = pos;
        const closeIdx = attrStr.indexOf(quote, pos);
        if (closeIdx === -1) {
          val = attrStr.slice(valStart);
          pos = len;
        } else {
          val = attrStr.slice(valStart, closeIdx);
          pos = closeIdx + 1;
        }
      } else {
        const valStart = pos;
        while (pos < len && !/[\s\/>]/.test(attrStr[pos])) pos++;
        val = attrStr.slice(valStart, pos);
      }
      const key = name.toLowerCase();
      if (!attrs.has(key)) attrs.set(key, decodeXmlEntities(val));
    }
  }
  return attrs;
}

function parseSvgLengthPt(raw) {
  if (typeof raw !== 'string') return 0;
  const trimmed = raw.trim();
  if (!trimmed) return 0;
  const m = trimmed.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(pt|px|mm|cm|in)?$/i);
  if (!m) return 0;
  const val = Number(m[1]);
  if (!Number.isFinite(val)) return 0;
  const unit = (m[2] || '').toLowerCase();
  if (unit === 'mm') return (val * 72.0) / 25.4;
  if (unit === 'cm') return (val * 72.0) / 2.54;
  if (unit === 'in') return val * 72.0;
  return val;
}

function extractRootSvgAttrs(svgText) {
  if (!svgText) return '';
  const len = svgText.length;
  let pos = (len > 0 && svgText.charCodeAt(0) === 0xfeff) ? 1 : 0;
  while (pos < len) {
    while (pos < len && /\s/.test(svgText[pos])) pos++;
    if (pos >= len) break;
    if (svgText.startsWith('<!--', pos)) {
      const end = svgText.indexOf('-->', pos + 4);
      pos = end === -1 ? len : end + 3;
      continue;
    }
    if (svgText.startsWith('<?', pos)) {
      const end = svgText.indexOf('?>', pos + 2);
      pos = end === -1 ? len : end + 2;
      continue;
    }
    if (svgText.startsWith('<!', pos)) {
      pos = skipXmlDeclaration(svgText, pos);
      continue;
    }
    break;
  }
  const rest = svgText.slice(pos);
  const m = rest.match(/^<(?:[a-zA-Z0-9_-]+:)?svg(?:\s+((?:[^"'>]|"[^"]*"|'[^']*')*))?\s*\/?>/i);
  return m ? (m[1] ?? '') : '';
}

async function main() {
  const rawArgs = process.argv.slice(2);
  const hasStrictFlag = rawArgs.includes('--strict-ds');
  const hasPaletteLockedFlag = rawArgs.includes('--palette-locked');
  const args = rawArgs.filter((a) => a !== '--strict-ds' && a !== '--palette-locked');
  const singleIdx = args.indexOf('--single');
  if (singleIdx === -1 || !args[singleIdx + 1]) {
    console.error('Usage: node audit_joy_xtra.mjs --single <svg_path> [expect_pen] [target_w_mm] [target_h_mm] [--strict-ds] [--palette-locked]');
    process.exit(2);
  }
  const svgPath = path.resolve(args[singleIdx + 1]);
  const failCli = (msg) => {
    console.log(JSON.stringify({
      pass: false,
      svg_path: svgPath,
      machine: 'Cricut Joy Xtra',
      mat_id: 'MARSMAT85X11',
      layers: 0,
      mats: 0,
      pen: 0,
      ghost_layer_count: 0,
      malformed_pen: 0,
      error: msg,
      scale_err_mm: 999,
    }));
    process.exit(1);
  };
  let expectPen = 0;
  if (args[singleIdx + 2] !== undefined) {
    const parsedPen = parseStrictFiniteNumber(args[singleIdx + 2]);
    if (!Number.isInteger(parsedPen) || parsedPen < 0) {
      failCli(`Invalid expect_pen argument: "${args[singleIdx + 2]}" must be a non-negative integer.`);
    }
    expectPen = parsedPen;
  }
  const dimArgs = args.slice(singleIdx + 3);
  let targetWMm = null;
  let targetHMm = null;
  if (dimArgs.length === 1 || dimArgs.length > 2) {
    failCli(`Invalid target dimensions: expected 0 or 2 arguments (target_w_mm target_h_mm), got ${dimArgs.length}.`);
  } else if (dimArgs.length === 2) {
    targetWMm = parseStrictFiniteNumber(dimArgs[0]);
    targetHMm = parseStrictFiniteNumber(dimArgs[1]);
    if (!Number.isFinite(targetWMm) || !Number.isFinite(targetHMm) || targetWMm <= 0 || targetHMm <= 0) {
      failCli(`Invalid target dimensions: target_w_mm="${dimArgs[0]}", target_h_mm="${dimArgs[1]}" must be finite positive numbers.`);
    }
  }

  await import(pathToFileURL(path.join(__dirname, 'cricanvas_test_bundle.mjs')).href);
  const wasmModule = await WebAssembly.compile(fs.readFileSync(path.join(__dirname, 'CriCanvas.wasm')));
  await globalThis.__bootCriCanvas({ module: wasmModule });
  const { CriCanvas, CriGeo } = globalThis.__criExports;

  const mf = JSON.parse(fs.readFileSync(path.join(__dirname, 'found_MachineFamilies.json'), 'utf8'));
  const fam = mf.find((f) => f.machineFamilyType === 12 || f.nameLong_i18n === 'Cricut Joy Xtra');
  const mt = fam.matTypes.find((m) => m.type === 0);
  const tools = [
    new CriCanvas.ToolType.Cut('drag'),
    new CriCanvas.ToolType.Draw(CriCanvas.CanvasColor.fromRgbHex('#000000'), 0.4),
  ];
  const insets = CriCanvas.Insets.init(
    new CriGeo.Inset(mt.materialBorder.left, mt.materialBorder.right, mt.materialBorder.top, mt.materialBorder.bottom),
    new CriGeo.Inset(mt.materialMargin.left, mt.materialMargin.right, mt.materialMargin.top, mt.materialMargin.bottom),
    new CriGeo.Inset(mt.materialPadding.left, mt.materialPadding.right, mt.materialPadding.top, mt.materialPadding.bottom)
  );
  const c = mt.materialSizes.find((s) => s.materialSizeID === 'MARSMAT85X11');
  if (!c) throw new Error('MARSMAT85X11 not found in found_MachineFamilies.json');
  const prefSize = CriCanvas.Size.init(c.materialSizeID, c.imperialName_i18n, c.width, c.height, new CriCanvas.Customizability.None());
  const sizes = [CriCanvas.MaterialMetrics.init(prefSize, true, false, false)];
  const templates = CriCanvas.Composition.matTemplates('mat', new CriGeo.Size(c.width, c.height), [], insets, sizes, tools, undefined);

  const svg = fs.readFileSync(svgPath, 'utf8');
  const svgBytes = Buffer.byteLength(svg, 'utf8');
  const svgKb = Number((svgBytes / 1024).toFixed(2));
  const rootSvgAttrs = extractRootSvgAttrs(svg);
  const st = CriCanvas.CanvasState.empty(CriCanvas.EncryptionSource.noop);
  if (
    typeof st.updateCanvasValidationSettings === 'function' &&
    CriCanvas.MachineFamilyInfo?.init &&
    CriCanvas.ValidationSettings?.init &&
    CriCanvas.PenColorNibSize?.init
  ) {
    const valMaxSizes = new Map();
    for (const tt of tools) valMaxSizes.set(tt, new CriGeo.Size(594, 774));
    const valMachineFamily = CriCanvas.MachineFamilyInfo.init(
      valMaxSizes,
      0,
      0,
      tools,
      false,
      { defaultPtcSize: new CriGeo.Size(594, 774) }
    );
    const valMachinePens = JOY_XTRA_FINE_PEN_HEXES.map((hx) =>
      CriCanvas.PenColorNibSize.init(CriCanvas.CanvasColor.fromRgbHex(hx), 0.4)
    );
    const valSettings = CriCanvas.ValidationSettings.init({
      machineFamily: valMachineFamily,
      internetAvailable: true,
      isAutoResizeNonPtcEnabled: false,
      selectedMachinePens: valMachinePens,
      useCriGeoGridLayout: false,
    });
    st.updateCanvasValidationSettings(valSettings);
  }
  const insertOpts = CriCanvas.InsertionOptions?.create
    ? { options: CriCanvas.InsertionOptions.create({ processCricutAttributes: true }) }
    : undefined;
  if (insertOpts) {
    st.insertFromSVG(svg, insertOpts);
  } else {
    st.insertFromSVG(svg);
  }

  const nativeValidationErrors = [];
  let nativeValidationBlockingCount = 0;
  if (typeof st.validateCanvas === 'function') {
    const valMap = st.validateCanvas();
    if (valMap && typeof valMap.entries === 'function') {
      for (const [, errs] of valMap.entries()) {
        for (const err of (errs || [])) {
          const msg = typeof err?.toString === 'function' ? err.toString() : String(err);
          nativeValidationErrors.push(msg);
          if (err?.isBlocking) nativeValidationBlockingCount++;
        }
      }
    }
  }

  // Parse SVG tree and <style> rules once for <defs>/<use> resolution, non-<path> primitives, CSS/inline visibility detection, and pen contract checks
  const svgTree = parseSvgTree(svg);
  const cssRules = parseSvgStylesheets(svgTree);
  const nodeHiddenInDoc = (n) => isNodeHidden(n, cssRules);
  const svgIdMap = buildIdMap(svgTree);
  const rootSvgNode = svgTree.children.find((n) => n.tag === 'svg') || null;
  const drawGroupIds = new Set();
  const nativeDrawGroupIds = new Set();
  const validPenGroupChildren = new Set();
  const drawHostById = new Map();
  const rawPenGroupHasPath = new Map();
  const seenRenderedIds = new Set();
  const allXmlIds = new Set();
  const xmlDuplicateIds = new Set();
  const defsDefinedIds = new Set();
  const defsUsedIds = new Set();
  const duplicateLayerIds = new Set();
  const distinctCutHexes = new Set();
  const normHexColor = (raw) => {
    if (!raw) return '';
    const s = String(raw).trim().toLowerCase();
    if (s === 'black') return '#000000';
    if (s === 'white') return '#FFFFFF';
    if (/^#[0-9a-f]{6}$/.test(s)) return s.toUpperCase();
    if (/^#[0-9a-f]{3}$/.test(s)) return ('#' + s[1] + s[1] + s[2] + s[2] + s[3] + s[3]).toUpperCase();
    return '';
  };
  let unnamedDrawGroups = 0;
  let rawHiddenCutCount = 0;
  let rawHiddenPenCount = 0;

  const indexXmlIdsAndDefs = (node, inDefs) => {
    if (!node) return;
    const nextInDefs = inDefs || node.tag === 'defs' || node.tag === 'symbol';
    const rawId = (node.attrs?.get('id') ?? '').trim();
    if (rawId) {
      if (allXmlIds.has(rawId)) {
        xmlDuplicateIds.add(rawId);
        duplicateLayerIds.add(rawId);
      } else {
        allXmlIds.add(rawId);
      }
      if (nextInDefs) defsDefinedIds.add(rawId);
    }
    for (const ch of node.children || []) {
      indexXmlIdsAndDefs(ch, nextInDefs);
    }
  };
  if (rootSvgNode) indexXmlIdsAndDefs(rootSvgNode, false);

  const collectDefsUsedFromUse = (useNode, useStack = new Set(), useDepth = 0) => {
    if (!useNode || useDepth >= MAX_USE_DEPTH) return;
    const href = getUseHref(useNode);
    if (!href.startsWith('#')) return;
    const tid = href.slice(1).trim();
    if (!tid || useStack.has(tid)) return;
    const target = svgIdMap.get(tid);
    if (!target) return;
    const nextStack = new Set(useStack);
    nextStack.add(tid);
    const walkTarget = (n) => {
      const nid = (n.attrs?.get('id') ?? '').trim();
      if (nid && defsDefinedIds.has(nid)) defsUsedIds.add(nid);
      if (n.tag === 'use') {
        collectDefsUsedFromUse(n, nextStack, useDepth + 1);
        return;
      }
      for (const ch of n.children || []) {
        walkTarget(ch);
      }
    };
    walkTarget(target);
  };

  const recordRenderedId = (rawId) => {
    const cleanId = (rawId ?? '').trim();
    if (!cleanId) return;
    if (seenRenderedIds.has(cleanId)) {
      xmlDuplicateIds.add(cleanId);
      duplicateLayerIds.add(cleanId);
    } else {
      seenRenderedIds.add(cleanId);
    }
  };
  const hasNonEmptyDrawD = (dStr) => {
    if (!dStr || !dStr.trim()) return false;
    if (/[LHVCSQTAlhvcsqta]/.test(dStr)) return true;
    const nums = dStr.match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g) || [];
    return /[Mm]/.test(dStr) && nums.length >= 4;
  };
  const inspectUseGeometry = (useNode, parentHidden, parentPaint, isPen = false, useStack = new Set(), useDepth = 0) => {
    if (useDepth >= MAX_USE_DEPTH) return { hasVisible: false, hasHidden: false };
    const href = getUseHref(useNode);
    if (!href.startsWith('#')) return { hasVisible: false, hasHidden: false };
    const tid = href.slice(1).trim();
    if (!tid || useStack.has(tid)) return { hasVisible: false, hasHidden: false };
    const target = svgIdMap.get(tid);
    if (!target) return { hasVisible: false, hasHidden: false };
    const nextStack = new Set(useStack);
    nextStack.add(tid);
    const uHidden = parentHidden || nodeHiddenInDoc(useNode);
    const uPaint = resolveNodePaint(useNode, parentPaint, cssRules);
    const checkTarget = (node, hid, curPaint) => {
      const nHid = hid || nodeHiddenInDoc(node);
      const nPaint = resolveNodePaint(node, curPaint, cssRules);
      if (SHAPE_SVG_TAGS.has(node.tag)) {
        const dStr = shapeNodeToPathD(node);
        if (!hasNonEmptyDrawD(dStr)) return { hasVisible: false, hasHidden: false };
        const zeroPaint = isPen ? isZeroPaintPen(nPaint) : isZeroPaintCut(nPaint);
        return (nHid || zeroPaint) ? { hasVisible: false, hasHidden: true } : { hasVisible: true, hasHidden: false };
      }
      if (node.tag === 'use') {
        return inspectUseGeometry(node, nHid, nPaint, isPen, nextStack, useDepth + 1);
      }
      if (SKIP_NON_RENDERED_TAGS.has(node.tag) && node.tag !== 'symbol') {
        return { hasVisible: false, hasHidden: false };
      }
      let vis = false;
      let h = false;
      for (const ch of node.children || []) {
        if (SKIP_NON_RENDERED_TAGS.has(ch.tag)) continue;
        const r = checkTarget(ch, nHid, nPaint);
        if (r.hasVisible) vis = true;
        if (r.hasHidden) h = true;
      }
      return { hasVisible: vis, hasHidden: h };
    };
    return checkTarget(target, uHidden, uPaint);
  };

  const scanRenderedNode = (node, gStack, parentHidden, parentPaint) => {
    const tag = node.tag;
    if (SKIP_NON_RENDERED_TAGS.has(tag)) return;
    const aMap = node.attrs;
    const nodeHidden = parentHidden || nodeHiddenInDoc(node);
    const nodePaint = resolveNodePaint(node, parentPaint, cssRules);
    if (tag === 'g') {
      const opVal = (aMap.get('data-operation') ?? '').trim().toLowerCase();
      const hasDrawOp = opVal === 'draw';
      const gid = (aMap.get('id') ?? '').trim();
      recordRenderedId(gid);
      const parentG = gStack.length > 0 ? gStack[gStack.length - 1] : null;
      const mPenId = gid ? gid.match(/^(.*)_Pen_#?([0-9A-Fa-f]{6})$/) : null;
      const expectedPenGroupId = mPenId ? `${mPenId[1]}_PenGroup` : null;
      const insidePenGroup = Boolean(parentG && parentG.gid && expectedPenGroupId && parentG.gid === expectedPenGroupId);
      let penId = null;
      if (hasDrawOp) {
        if (gid) {
          drawGroupIds.add(gid);
          penId = gid;
          if (insidePenGroup) {
            validPenGroupChildren.add(gid);
          } else {
            unnamedDrawGroups++;
          }
        } else {
          unnamedDrawGroups++;
        }
      } else if (gid && gid.includes('_Pen_') && !gid.endsWith('_PenGroup')) {
        // Strict pen contract: *_Pen_* <g> must explicitly declare data-operation="draw"
        penId = gid;
        unnamedDrawGroups++;
      }
      if (penId) {
        const hostVal = aMap.get('data-host-layer');
        if (hostVal !== undefined) drawHostById.set(penId, hostVal);
        if (!rawPenGroupHasPath.has(penId)) {
          rawPenGroupHasPath.set(penId, false);
        }
      }
      const insidePenAncestor = gStack.some((g) => Boolean(g.penId));
      if (!parentHidden && nodeHiddenInDoc(node)) {
        rawHiddenCutCount++;
        if (penId || insidePenAncestor) {
          rawHiddenPenCount++;
        }
      }
      gStack.push({ gid, penId });
      for (const ch of node.children) {
        scanRenderedNode(ch, gStack, nodeHidden, nodePaint);
      }
      gStack.pop();
      return;
    }
    if (SHAPE_SVG_TAGS.has(tag) || tag === 'use') {
      if (tag === 'use') collectDefsUsedFromUse(node);
      const pid = (aMap.get('id') ?? '').trim();
      recordRenderedId(pid);
      const shapeOp = (aMap.get('data-operation') ?? '').trim().toLowerCase();
      const insidePenG = gStack.some((g) => Boolean(g.penId));
      const isPenNamed = Boolean(pid && pid.includes('_Pen_') && !pid.endsWith('_PenGroup'));
      if ((shapeOp === 'draw' || isPenNamed) && !insidePenG) {
        // Bare draw/pen shape or <use> outside a valid paired _Pen_ <g> is malformed
        unnamedDrawGroups++;
        if (tag === 'use') {
          if (inspectUseGeometry(node, nodeHidden, parentPaint, true).hasHidden) {
            rawHiddenCutCount++;
            rawHiddenPenCount++;
          }
        } else if ((nodeHidden || isZeroPaintPen(nodePaint)) && hasNonEmptyDrawD(shapeNodeToPathD(node))) {
          rawHiddenCutCount++;
          rawHiddenPenCount++;
        }
      }
      if (insidePenG) {
        let hasGeom = false;
        if (tag === 'use') {
          const uRes = inspectUseGeometry(node, nodeHidden, parentPaint, true);
          hasGeom = uRes.hasVisible;
          if (uRes.hasHidden) {
            rawHiddenCutCount++;
            rawHiddenPenCount++;
          }
        } else {
          const hasD = hasNonEmptyDrawD(shapeNodeToPathD(node));
          const zeroPen = isZeroPaintPen(nodePaint);
          if (nodeHidden || (hasD && zeroPen)) {
            if (hasD || nodeHiddenInDoc(node)) {
              rawHiddenCutCount++;
              rawHiddenPenCount++;
            }
          } else {
            hasGeom = hasD;
          }
        }
        if (hasGeom) {
          const nativeOutType = (aMap.get('cricut:layeroutputtype') ?? '').replace(/['"\s]/g, '').toLowerCase();
          for (const g of gStack) {
            if (g.penId) {
              rawPenGroupHasPath.set(g.penId, true);
              if (nativeOutType === 'draw') nativeDrawGroupIds.add(g.penId);
            }
          }
        }
      } else if (!(shapeOp === 'draw' || isPenNamed)) {
        if (!parentHidden) {
          if (tag === 'use') {
            const uRes = inspectUseGeometry(node, nodeHidden, parentPaint, false);
            if (uRes.hasHidden) rawHiddenCutCount++;
            else if (uRes.hasVisible) {
              const hxUse = normHexColor(nodePaint.fill);
              if (hxUse) distinctCutHexes.add(hxUse);
            }
          } else if ((nodeHiddenInDoc(node) || isZeroPaintCut(nodePaint)) && hasNonEmptyDrawD(shapeNodeToPathD(node))) {
            rawHiddenCutCount++;
          } else if (!nodeHiddenInDoc(node) && !isZeroPaintCut(nodePaint) && hasNonEmptyDrawD(shapeNodeToPathD(node))) {
            const hxCut = normHexColor(nodePaint.fill);
            if (hxCut) distinctCutHexes.add(hxCut);
          }
        }
      }
      return;
    }
    for (const ch of node.children) {
      scanRenderedNode(ch, gStack, nodeHidden, nodePaint);
    }
  };
  if (rootSvgNode) {
    const rootHidden = nodeHiddenInDoc(rootSvgNode);
    const rootPaint = resolveNodePaint(rootSvgNode, DEFAULT_SVG_PAINT, cssRules);
    if (rootHidden) rawHiddenCutCount++;
    for (const ch of rootSvgNode.children) {
      scanRenderedNode(ch, [], rootHidden, rootPaint);
    }
  }

  const items = st.layerPanelItems || [];
  const parentByItemId = new Map();
  const childrenByParentId = new Map();
  const itemsByTitle = new Map();
  const levelStack = [];
  for (const it of items) {
    const lvl = Number.isFinite(Number(it.nestedLevel)) ? Number(it.nestedLevel) : 0;
    while (levelStack.length > lvl) levelStack.pop();
    const parent = levelStack.length > 0 ? levelStack[levelStack.length - 1] : null;
    const parentId = parent ? parent.id : null;
    parentByItemId.set(it.id, parent);
    if (!childrenByParentId.has(parentId)) childrenByParentId.set(parentId, []);
    childrenByParentId.get(parentId).push(it);
    levelStack.push(it);
    const ttl = it.displayTitle ? it.displayTitle() : '';
    if (ttl) {
      if (!itemsByTitle.has(ttl)) itemsByTitle.set(ttl, []);
      itemsByTitle.get(ttl).push(it);
      if (itemsByTitle.get(ttl).length > 1) {
        const sameParentCount = itemsByTitle.get(ttl).filter(
          (prev) => (parentByItemId.get(prev.id)?.id ?? null) === parentId
        ).length;
        const isLegitDefsReuse = (
          defsUsedIds.has(ttl) &&
          !xmlDuplicateIds.has(ttl) &&
          !drawGroupIds.has(ttl) &&
          !ttl.includes('_Pen_') &&
          !ttl.endsWith('_PenGroup') &&
          parentId !== null &&
          sameParentCount <= 1
        );
        if (!isLegitDefsReuse) {
          duplicateLayerIds.add(ttl);
        }
      }
    }
  }

  const resolveHostCutItem = (penItem, cutTitle, expectedPenGroupTitle = null) => {
    let anc = parentByItemId.get(penItem.id) || null;
    let penGroupAnc = null;
    while (anc) {
      const at = anc.displayTitle ? anc.displayTitle() : '';
      if (expectedPenGroupTitle ? (at === expectedPenGroupTitle) : at.endsWith('_PenGroup')) {
        penGroupAnc = anc;
        break;
      }
      anc = parentByItemId.get(anc.id) || null;
    }
    if (penGroupAnc) {
      const siblings = childrenByParentId.get(penGroupAnc.id) || [];
      const sibMatches = siblings.filter((s) => (s.displayTitle ? s.displayTitle() : '') === cutTitle);
      if (sibMatches.length === 1) return sibMatches[0];
      if (sibMatches.length > 1) {
        duplicateLayerIds.add(cutTitle);
        return null;
      }
    }
    const globalMatches = itemsByTitle.get(cutTitle) || [];
    if (globalMatches.length === 1) return globalMatches[0];
    if (globalMatches.length > 1) duplicateLayerIds.add(cutTitle);
    return null;
  };

  const validBox = (b) => Boolean(
    b && b.size &&
    Number.isFinite(b.minX) && Number.isFinite(b.minY) &&
    Number.isFinite(b.maxX) && Number.isFinite(b.maxY) &&
    Number.isFinite(b.size.width) && Number.isFinite(b.size.height)
  );

  const penGroupsByCut = new Map();
  const expectedPenPairs = [];
  const checkedPenTitles = new Set();
  let penCount = 0;
  let penPaired = 0;
  let malformedPenCount = unnamedDrawGroups + rawHiddenPenCount;

  for (const it of items) {
    const ttl = it.displayTitle ? it.displayTitle() : '';
    const hasDrawOp = drawGroupIds.has(ttl);
    const isPenCandidate = ttl.includes('_Pen_') || hasDrawOp;
    // Only skip container _PenGroup wrappers that do NOT themselves declare data-operation="draw"
    if (!isPenCandidate || (ttl.endsWith('_PenGroup') && !hasDrawOp)) continue;
    checkedPenTitles.add(ttl);
    const m = ttl.match(/^(.*)_Pen_#?([0-9A-Fa-f]{6})$/);
    if (!m) {
      malformedPenCount++;
      continue;
    }
    const expectedPenGroupTitle = `${m[1]}_PenGroup`;
    const cutTitle = `${m[1]}_Cut`;
    // Strict pen contract parity: must be a <g data-operation="draw"> child of exact {base_id}_PenGroup (sibling of {base_id}_Cut)
    const parentItem = parentByItemId.get(it.id) || null;
    const parentTitle = parentItem && parentItem.displayTitle ? parentItem.displayTitle() : '';
    if (!hasDrawOp || !validPenGroupChildren.has(ttl) || parentTitle !== expectedPenGroupTitle) {
      malformedPenCount++;
      continue;
    }
    // If data-host-layer is present, enforce exact consistency with paired *_Cut host layer
    if (drawHostById.has(ttl) && drawHostById.get(ttl) !== cutTitle) {
      malformedPenCount++;
      continue;
    }
    // Reject raw SVG pen groups with no non-empty <path d="..."> draw geometry
    if (rawPenGroupHasPath.has(ttl) && !rawPenGroupHasPath.get(ttl)) {
      malformedPenCount++;
      continue;
    }
    // Reject empty / 0x0 pt pen geometry in CriCanvas.wasm
    st.singleSelectItemWithID(it.id);
    const pBox = st.rootAlignedSelectionBox;
    if (!validBox(pBox) || (pBox.size.width <= 0.01 && pBox.size.height <= 0.01)) {
      malformedPenCount++;
      continue;
    }
    const cutItem = resolveHostCutItem(it, cutTitle, expectedPenGroupTitle);
    // Require paired {base_id}_Cut to be a sibling inside the exact same {base_id}_PenGroup (never an enclosing ancestor)
    if (cutItem && (parentByItemId.get(cutItem.id) !== parentItem || parentTitle !== expectedPenGroupTitle)) {
      malformedPenCount++;
      continue;
    }
    // Enforce geometric containment of pen strokes inside paired *_Cut sheet bounds (0.5 pt tolerance)
    let cBox = null;
    if (cutItem) {
      st.singleSelectItemWithID(cutItem.id);
      cBox = st.rootAlignedSelectionBox;
      if (
        !validBox(cBox) ||
        pBox.minX < cBox.minX - 0.5 ||
        pBox.minY < cBox.minY - 0.5 ||
        pBox.maxX > cBox.maxX + 0.5 ||
        pBox.maxY > cBox.maxY + 0.5
      ) {
        malformedPenCount++;
        continue;
      }
      st.singleSelectItemWithID(it.id);
    }
    if (duplicateLayerIds.has(cutTitle) || duplicateLayerIds.has(ttl)) {
      malformedPenCount++;
      continue;
    }
    if (!nativeDrawGroupIds.has(ttl)) {
      st.updateLayerOperation(
        new CriCanvas.LayerOperation.Draw(
          new CriCanvas.LayerOperationDraw.Pen(CriCanvas.CanvasColor.fromRgbHex(`#${m[2].toUpperCase()}`), 0.4)
        )
      );
    }
    penCount++;
    if (cutItem && validBox(cBox)) {
      penPaired++;
      expectedPenPairs.push({
        penTitle: ttl,
        cutTitle,
        prePenBox: {
          minX: pBox.minX,
          minY: pBox.minY,
          maxX: pBox.maxX,
          maxY: pBox.maxY,
          width: pBox.size.width,
          height: pBox.size.height,
        },
        preCutBox: {
          minX: cBox.minX,
          minY: cBox.minY,
          maxX: cBox.maxX,
          maxY: cBox.maxY,
          width: cBox.size.width,
          height: cBox.size.height,
        },
      });
      if (parentItem?.type?.type !== 'attached') {
        if (!penGroupsByCut.has(cutItem.id)) penGroupsByCut.set(cutItem.id, []);
        penGroupsByCut.get(cutItem.id).push(it.id);
      }
    }
  }
  for (const [gid, hasPath] of rawPenGroupHasPath.entries()) {
    if (!hasPath && !checkedPenTitles.has(gid)) {
      malformedPenCount++;
    }
  }
  malformedPenCount += duplicateLayerIds.size;

  // Verify EVERY expected cut layer AND every pen leaf descendant has non-zero imported CriCanvas.wasm bounds
  // (catches visibility="hidden" 0x0 cut layers AND 0x0 ghost pen child layers!)
  let cutLayersCount = 0;
  let zeroBoundsCutCount = 0;
  let inPenDescLevel = null;
  for (const it of items) {
    const lvl = Number.isFinite(Number(it.nestedLevel)) ? Number(it.nestedLevel) : 0;
    if (inPenDescLevel !== null) {
      if (lvl > inPenDescLevel) {
        if ((it.childCount || 0) === 0) {
          st.singleSelectItemWithID(it.id);
          const penChildBox = st.rootAlignedSelectionBox;
          if (!validBox(penChildBox) || (penChildBox.size.width <= 0.01 && penChildBox.size.height <= 0.01)) {
            zeroBoundsCutCount++;
            malformedPenCount++;
          }
        }
        continue;
      }
      inPenDescLevel = null;
    }
    const ttl = it.displayTitle ? it.displayTitle() : '';
    const isPenOrDraw = ttl.includes('_Pen_') || drawGroupIds.has(ttl);
    if (isPenOrDraw && !ttl.endsWith('_PenGroup')) {
      inPenDescLevel = lvl;
      continue;
    }
    if ((it.childCount || 0) !== 0) {
      if (ttl.endsWith('_PenGroup')) {
        st.singleSelectItemWithID(it.id);
        const pgBox = st.rootAlignedSelectionBox;
        if (!validBox(pgBox) || pgBox.size.width <= 0.01 || pgBox.size.height <= 0.01) {
          zeroBoundsCutCount++;
        }
      }
      continue;
    }
    cutLayersCount++;
    st.singleSelectItemWithID(it.id);
    const cutBox = st.rootAlignedSelectionBox;
    if (!validBox(cutBox) || cutBox.size.width <= 0.01 || cutBox.size.height <= 0.01) {
      zeroBoundsCutCount++;
    }
  }
  st.deselectAll();

  for (const [cutId, penIds] of penGroupsByCut.entries()) {
    st.singleSelectItemWithID(cutId);
    for (const pid of penIds) st.multiSelectItemWithID(pid);
    st.attach();
  }

  // Measure actual CriCanvas.wasm imported geometry dimensions directly from CanvasState
  st.selectAll();
  const wasmCanvasWPt = Number(st.selectedWidth || 0);
  const wasmCanvasHPt = Number(st.selectedHeight || 0);
  const rootBox = st.rootAlignedSelectionBox;
  const wasmRootWPt = Number(rootBox?.size?.width || wasmCanvasWPt || 0);
  const wasmRootHPt = Number(rootBox?.size?.height || wasmCanvasHPt || 0);
  st.deselectAll();

  const comp = CriCanvas.Composition.init(st, templates, 'mat', { preferredMaterialSize: prefSize, layoutFromMinXMaxY: false });
  const layoutStr = comp.layoutResult ? comp.layoutResult.toString() : comp.toString();
  // Require strict LayoutResult.Content.success (rejects BOTH failure and partialSuccess)
  const layoutSuccess = layoutStr.includes('LayoutResult.Content.success') && comp.mats.length > 0;

  // Enforce strict Joy Xtra roller width (<=594pt) and mat height (<=774pt) + measure real imported geometry bounds
  let allFit = layoutSuccess;
  let maxGeomWPt = 0;
  let maxGeomHPt = 0;
  let penAttachedOnMat = 0;
  let matPlacedItems = 0;
  let matZeroBoundsCutCount = 0;
  let matZeroBoundsPenCount = 0;
  const matchedPenTitles = new Set();

  const matLayerGroups = [];
  let rawMatMixingCount = 0;

  for (const m of comp.mats) {
    const cr = m.consumedRectangle?.size;
    if (
      !cr ||
      !Number.isFinite(cr.width) ||
      !Number.isFinite(cr.height) ||
      cr.width <= 0.01 ||
      cr.height <= 0.01 ||
      cr.width > 594.01 ||
      cr.height > 774.01
    ) {
      allFit = false;
    }
    if (cr) {
      maxGeomWPt = Math.max(maxGeomWPt, cr.width);
      maxGeomHPt = Math.max(maxGeomHPt, cr.height);
    }
    const matCs = m.canvasState;
    const mItems = matCs?.layerPanelItems || [];
    const topMatItems = mItems.filter((x) => (Number.isFinite(Number(x.nestedLevel)) ? Number(x.nestedLevel) : 0) === 0);
    matLayerGroups.push(topMatItems.map((x) => (x.displayTitle ? x.displayTitle() : '') || String(x.id || '')));
    if (topMatItems.length > 1) {
      rawMatMixingCount += (topMatItems.length - 1);
    }
    const matParentById = new Map();
    const matItemByTitle = new Map();
    const matLevelStack = [];
    for (const x of mItems) {
      const xLvl = Number.isFinite(Number(x.nestedLevel)) ? Number(x.nestedLevel) : 0;
      while (matLevelStack.length > xLvl) matLevelStack.pop();
      const xParent = matLevelStack.length > 0 ? matLevelStack[matLevelStack.length - 1] : null;
      matParentById.set(x.id, xParent);
      matLevelStack.push(x);
      const xt = x.displayTitle ? x.displayTitle() : '';
      if (xt && !matItemByTitle.has(xt)) matItemByTitle.set(xt, x);
    }
    const findAttachedAncestorId = (item) => {
      let anc = item ? matParentById.get(item.id) : null;
      while (anc) {
        if (anc.type && anc.type.type === 'attached') return anc.id;
        anc = matParentById.get(anc.id) || null;
      }
      return null;
    };
    const selectMatItemBox = (itemId) => {
      if (!matCs || typeof matCs.singleSelectItemWithID !== 'function') return null;
      matCs.singleSelectItemWithID(itemId);
      return matCs.rootAlignedSelectionBox;
    };
    const attachOffsetTolPt = 1.0 * 72.0 / 25.4;
    for (const pair of expectedPenPairs) {
      const { penTitle: pTitle, cutTitle: cTitle, prePenBox, preCutBox } = pair;
      if (matchedPenTitles.has(pTitle)) continue;
      const pItem = matItemByTitle.get(pTitle);
      const cItem = matItemByTitle.get(cTitle);
      if (!pItem || !cItem) continue;
      const pAttachId = findAttachedAncestorId(pItem);
      const cAttachId = findAttachedAncestorId(cItem);
      if (!pAttachId || pAttachId !== cAttachId) continue;
      const mpBox = selectMatItemBox(pItem.id);
      const mcBox = selectMatItemBox(cItem.id);
      if (!validBox(mpBox) || !validBox(mcBox)) continue;
      const dL = prePenBox.minX - preCutBox.minX;
      const dT = prePenBox.minY - preCutBox.minY;
      const dR = preCutBox.maxX - prePenBox.maxX;
      const dB = preCutBox.maxY - prePenBox.maxY;
      const mL = mpBox.minX - mcBox.minX;
      const mT = mpBox.minY - mcBox.minY;
      const mR = mcBox.maxX - mpBox.maxX;
      const mB = mcBox.maxY - mpBox.maxY;
      const rotCandidates = [
        { m: [dL, dT, dR, dB], w: prePenBox.width, h: prePenBox.height },
        { m: [dB, dL, dT, dR], w: prePenBox.height, h: prePenBox.width },
        { m: [dR, dB, dL, dT], w: prePenBox.width, h: prePenBox.height },
        { m: [dT, dR, dB, dL], w: prePenBox.height, h: prePenBox.width },
      ];
      const offsetPreserved = rotCandidates.some((cand) =>
        Math.abs(mL - cand.m[0]) <= attachOffsetTolPt &&
        Math.abs(mT - cand.m[1]) <= attachOffsetTolPt &&
        Math.abs(mR - cand.m[2]) <= attachOffsetTolPt &&
        Math.abs(mB - cand.m[3]) <= attachOffsetTolPt &&
        Math.abs(mpBox.size.width - cand.w) <= attachOffsetTolPt &&
        Math.abs(mpBox.size.height - cand.h) <= attachOffsetTolPt
      );
      if (offsetPreserved) {
        matchedPenTitles.add(pTitle);
        penAttachedOnMat++;
      }
    }
    let inMatPenLvl = null;
    for (const x of mItems) {
      const xLvl = Number.isFinite(Number(x.nestedLevel)) ? Number(x.nestedLevel) : 0;
      if (inMatPenLvl !== null) {
        if (xLvl > inMatPenLvl) {
          if ((x.childCount || 0) === 0 && matCs?.singleSelectItemWithID) {
            const mcBox = selectMatItemBox(x.id);
            if (!validBox(mcBox) || (mcBox.size.width <= 0.01 && mcBox.size.height <= 0.01)) {
              matZeroBoundsPenCount++;
            }
          }
          continue;
        }
        inMatPenLvl = null;
      }
      const xTitle = x.displayTitle ? x.displayTitle() : '';
      const xIsPen = (xTitle.includes('_Pen_') || drawGroupIds.has(xTitle)) && !xTitle.endsWith('_PenGroup');
      if (xIsPen) {
        inMatPenLvl = xLvl;
        if (matCs?.singleSelectItemWithID) {
          const mBox = selectMatItemBox(x.id);
          if (validBox(mBox) && (mBox.size.width > 0.01 || mBox.size.height > 0.01)) {
            matPlacedItems++;
          } else {
            matZeroBoundsPenCount++;
          }
        } else {
          matPlacedItems++;
        }
        continue;
      }
      if ((x.childCount || 0) !== 0) continue;
      if (matCs?.singleSelectItemWithID) {
        const mBox = selectMatItemBox(x.id);
        if (validBox(mBox) && mBox.size.width > 0.01 && mBox.size.height > 0.01) {
          matPlacedItems++;
        } else {
          matZeroBoundsCutCount++;
        }
      } else {
        matPlacedItems++;
      }
    }
    if (matCs && typeof matCs.deselectAll === 'function') {
      matCs.deselectAll();
    }
  }

  if (matZeroBoundsCutCount > 0) {
    zeroBoundsCutCount += matZeroBoundsCutCount;
  }
  if (matZeroBoundsPenCount > 0) {
    zeroBoundsCutCount += matZeroBoundsPenCount;
    malformedPenCount += matZeroBoundsPenCount;
  }

  // Inspect native CriCanvas.wasm Mat.manufacturingPackages() for cut-order parity & exact parsed Draw pen nibSize
  let mfgPackagesCount = 0;
  let mfgCutPackages = 0;
  let mfgDrawPackages = 0;
  const mfgDrawNibSizesMm = [];
  let mfgDrawNibMismatches = 0;
  let mfgCutOrderTotalHoles = 0;
  let mfgCutOrderOuterBeforeInnerSheets = 0;
  let mfgCutOrderOuterBeforeInnerHoles = 0;
  const bboxContainsPt = (b, pt) => Boolean(
    b && pt &&
    pt.x >= b.minX - 1e-6 && pt.x <= b.maxX + 1e-6 &&
    pt.y >= b.minY - 1e-6 && pt.y <= b.maxY + 1e-6
  );

  for (const m of comp.mats) {
    if (typeof m.manufacturingPackages !== 'function') continue;
    let pkgs = [];
    try {
      pkgs = m.manufacturingPackages() || [];
    } catch {
      pkgs = [];
    }
    const priorMatCutOuters = [];
    for (const pk of pkgs) {
      mfgPackagesCount++;
      const pkStr = typeof pk?.toString === 'function' ? pk.toString() : '';
      const isDrawPkg = pk?.toolType?.type === 'draw' || pkStr.includes('ToolType.draw');
      if (isDrawPkg) {
        mfgDrawPackages++;
        const mNib = pkStr.match(/nibSize:\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)/);
        if (mNib) {
          const nibVal = Number(mNib[1]);
          if (Number.isFinite(nibVal)) {
            mfgDrawNibSizesMm.push(Number(nibVal.toFixed(5)));
            if (Math.abs(nibVal - 0.4) > 0.005) {
              mfgDrawNibMismatches++;
              nativeValidationErrors.push(`PenNibSizeMismatch(nibSize: ${nibVal}, expected: 0.4)`);
              nativeValidationBlockingCount++;
            }
          }
        }
        continue;
      }

      mfgCutPackages++;
      const pathObj = pk?.path;
      const contours = pathObj?.contours || [];
      const depths = pathObj?.enclosedContourDepths || [];
      const nCont = contours.length;
      if (nCont === 0) continue;

      const meta = new Array(nCont);
      for (let ci = 0; ci < nCont; ci++) {
        const cont = contours[ci];
        meta[ci] = {
          cont,
          depth: Number(depths[ci] || 0),
          area: Math.abs(Number(cont?.signedArea || 0)),
          bounds: cont?.bounds || null,
          start: cont?.start || null,
          pathCache: null,
        };
      }
      const getContourPath = (entry) => {
        if (!entry.pathCache && entry.cont && CriGeo.Path?.fromContour) {
          entry.pathCache = CriGeo.Path.fromContour(entry.cont);
        }
        return entry.pathCache;
      };

      let pkgHasOuterFirst = false;
      for (let ci = 0; ci < nCont; ci++) {
        const cur = meta[ci];
        if (!cur.start || cur.area <= 1e-6) continue;
        let enclosedByPrior = false;
        if (cur.depth > 0) {
          mfgCutOrderTotalHoles++;
          for (let cj = 0; cj < ci; cj++) {
            const prev = meta[cj];
            if (prev.depth >= cur.depth || prev.area <= cur.area) continue;
            if (!bboxContainsPt(prev.bounds, cur.start)) continue;
            const pPrev = getContourPath(prev);
            if (pPrev && pPrev.contains(cur.start, 'evenOdd')) {
              enclosedByPrior = true;
              break;
            }
          }
        } else if (priorMatCutOuters.length > 0) {
          // Catch separate-<path> outer cut before inner cut on the same mat
          for (const prevOuter of priorMatCutOuters) {
            if (prevOuter.area <= cur.area) continue;
            if (!bboxContainsPt(prevOuter.bounds, cur.start)) continue;
            const pPrev = getContourPath(prevOuter);
            if (pPrev && pPrev.contains(cur.start, 'evenOdd')) {
              mfgCutOrderTotalHoles++;
              enclosedByPrior = true;
              break;
            }
          }
        }
        if (enclosedByPrior) {
          pkgHasOuterFirst = true;
          mfgCutOrderOuterBeforeInnerHoles++;
        }
      }
      if (pkgHasOuterFirst) {
        mfgCutOrderOuterBeforeInnerSheets++;
      }
      for (let ci = 0; ci < nCont; ci++) {
        if (meta[ci].depth === 0 && meta[ci].area > 1e-6) {
          priorMatCutOuters.push(meta[ci]);
        }
      }
    }
  }
  const mfgCutOrderInnerFirstPct = mfgCutOrderTotalHoles > 0
    ? Number(((100.0 * (mfgCutOrderTotalHoles - mfgCutOrderOuterBeforeInnerHoles)) / mfgCutOrderTotalHoles).toFixed(2))
    : 100.0;

  // Measure actual imported SVG vector path bounds with full affine transforms, all path commands, and <defs>/comment exclusion
  function parseTransformAttr(tStr) {
    let a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
    if (!tStr) return [a, b, c, d, e, f];
    const applyLocal = (ma, mb, mc, md, me, mf) => {
      const na = a * ma + c * mb;
      const nb = b * ma + d * mb;
      const nc = a * mc + c * md;
      const nd = b * mc + d * md;
      const ne = a * me + c * mf + e;
      const nf = b * me + d * mf + f;
      [a, b, c, d, e, f] = [na, nb, nc, nd, ne, nf];
    };
    for (const m of tStr.matchAll(/([a-zA-Z]+)\s*\(([^)]*)\)/g)) {
      const fn = m[1].trim();
      const vals = (m[2].match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g) || []).map(Number);
      if (fn === 'translate' && vals.length >= 1) {
        applyLocal(1, 0, 0, 1, vals[0], vals.length >= 2 ? vals[1] : 0);
      } else if (fn === 'scale' && vals.length >= 1) {
        applyLocal(vals[0], 0, 0, vals.length >= 2 ? vals[1] : vals[0], 0, 0);
      } else if (fn === 'rotate' && vals.length >= 1) {
        const rad = (vals[0] * Math.PI) / 180.0;
        const cosA = Math.cos(rad);
        const sinA = Math.sin(rad);
        if (vals.length >= 3) {
          applyLocal(1, 0, 0, 1, vals[1], vals[2]);
          applyLocal(cosA, sinA, -sinA, cosA, 0, 0);
          applyLocal(1, 0, 0, 1, -vals[1], -vals[2]);
        } else {
          applyLocal(cosA, sinA, -sinA, cosA, 0, 0);
        }
      } else if (fn === 'skewX' && vals.length >= 1) {
        applyLocal(1, 0, Math.tan((vals[0] * Math.PI) / 180.0), 1, 0, 0);
      } else if (fn === 'skewY' && vals.length >= 1) {
        applyLocal(1, Math.tan((vals[0] * Math.PI) / 180.0), 0, 1, 0, 0);
      } else if (fn === 'matrix' && vals.length >= 6) {
        applyLocal(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]);
      }
    }
    return [a, b, c, d, e, f];
  }

  function applyMat(mat, x, y) {
    return [mat[0] * x + mat[2] * y + mat[4], mat[1] * x + mat[3] * y + mat[5]];
  }

  function evalCubic1D(p0, p1, p2, p3, t) {
    const u = 1 - t;
    return u * u * u * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t * t * t * p3;
  }

  function evalQuad1D(p0, p1, p2, t) {
    const u = 1 - t;
    return u * u * p0 + 2 * u * t * p1 + t * t * p2;
  }

  function cubicExtremaT(p0, p1, p2, p3) {
    const qa = 3 * (-p0 + 3 * p1 - 3 * p2 + p3);
    const qb = 6 * (p0 - 2 * p1 + p2);
    const qc = 3 * (p1 - p0);
    const ts = [];
    if (Math.abs(qa) < 1e-9) {
      if (Math.abs(qb) > 1e-9) {
        const t = -qc / qb;
        if (t > 0 && t < 1) ts.push(t);
      }
    } else {
      const disc = qb * qb - 4 * qa * qc;
      if (disc >= 0) {
        const s = Math.sqrt(disc);
        for (const t of [(-qb - s) / (2 * qa), (-qb + s) / (2 * qa)]) {
          if (t > 0 && t < 1) ts.push(t);
        }
      }
    }
    return ts;
  }

  function quadExtremaT(p0, p1, p2) {
    const den = p0 - 2 * p1 + p2;
    if (Math.abs(den) < 1e-9) return [];
    const t = (p0 - p1) / den;
    return (t > 0 && t < 1) ? [t] : [];
  }

  function vecAngle(ux, uy, vx, vy) {
    const mag = Math.hypot(ux, uy) * Math.hypot(vx, vy);
    const cosV = Math.max(-1.0, Math.min(1.0, (ux * vx + uy * vy) / Math.max(1e-12, mag)));
    const ang = Math.acos(cosV);
    return (ux * vy - uy * vx) < 0 ? -ang : ang;
  }

  function includeArcBounds(includePt, curM, x0, y0, rxIn, ryIn, xRotDeg, largeArc, sweep, x1, y1) {
    const [tx0, ty0] = applyMat(curM, x0, y0);
    const [tx1, ty1] = applyMat(curM, x1, y1);
    includePt(tx0, ty0);
    includePt(tx1, ty1);
    if (x0 === x1 && y0 === y1) return;
    let rx = Math.abs(rxIn);
    let ry = Math.abs(ryIn);
    if (rx < 1e-9 || ry < 1e-9) return;
    const phi = ((xRotDeg % 360) * Math.PI) / 180.0;
    const cosP = Math.cos(phi);
    const sinP = Math.sin(phi);
    const dx2 = 0.5 * (x0 - x1);
    const dy2 = 0.5 * (y0 - y1);
    const x1p = cosP * dx2 + sinP * dy2;
    const y1p = -sinP * dx2 + cosP * dy2;
    const lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if (lam > 1.0) {
      const s = Math.sqrt(lam);
      rx *= s;
      ry *= s;
    }
    const rx2 = rx * rx;
    const ry2 = ry * ry;
    const x1p2 = x1p * x1p;
    const y1p2 = y1p * y1p;
    const num = Math.max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
    const den = Math.max(1e-12, rx2 * y1p2 + ry2 * x1p2);
    let coef = Math.sqrt(num / den);
    if (largeArc === sweep) coef = -coef;
    const cxp = coef * ((rx * y1p) / ry);
    const cyp = coef * (-(ry * x1p) / rx);
    const acx = cosP * cxp - sinP * cyp + 0.5 * (x0 + x1);
    const acy = sinP * cxp + cosP * cyp + 0.5 * (y0 + y1);
    const ux = (x1p - cxp) / rx;
    const uy = (y1p - cyp) / ry;
    const vx = (-x1p - cxp) / rx;
    const vy = (-y1p - cyp) / ry;
    const theta1 = vecAngle(1.0, 0.0, ux, uy);
    let dtheta = vecAngle(ux, uy, vx, vy);
    if (sweep === 0 && dtheta > 0) dtheta -= 2.0 * Math.PI;
    else if (sweep === 1 && dtheta < 0) dtheta += 2.0 * Math.PI;

    const [Xc, Yc] = applyMat(curM, acx, acy);
    const Ax = curM[0] * (rx * cosP) + curM[2] * (rx * sinP);
    const Bx = curM[0] * (-ry * sinP) + curM[2] * (ry * cosP);
    const Ay = curM[1] * (rx * cosP) + curM[3] * (rx * sinP);
    const By = curM[1] * (-ry * sinP) + curM[3] * (ry * cosP);
    const tMin = Math.min(theta1, theta1 + dtheta);
    const tMax = Math.max(theta1, theta1 + dtheta);
    for (const baseAng of [Math.atan2(Bx, Ax), Math.atan2(By, Ay)]) {
      const kStart = Math.ceil((tMin - baseAng) / Math.PI);
      const kEnd = Math.floor((tMax - baseAng) / Math.PI);
      for (let k = kStart; k <= kEnd; k++) {
        const ang = baseAng + k * Math.PI;
        if (ang >= tMin - 1e-9 && ang <= tMax + 1e-9) {
          includePt(Xc + Ax * Math.cos(ang) + Bx * Math.sin(ang), Yc + Ay * Math.cos(ang) + By * Math.sin(ang));
        }
      }
    }
  }

  function measureSvgPathBounds(rootNode, idMap) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const includePt = (x, y) => {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    };
    const mulMat = (m1, m2) => [
      m1[0] * m2[0] + m1[2] * m2[1],
      m1[1] * m2[0] + m1[3] * m2[1],
      m1[0] * m2[2] + m1[2] * m2[3],
      m1[1] * m2[2] + m1[3] * m2[3],
      m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
      m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    ];
    const applyViewportMat = (node, parentM, overrideW = null, overrideH = null) => {
      const aMap = node.attrs;
      const trVal = aMap.get('transform');
      let curM = trVal ? mulMat(parentM, parseTransformAttr(trVal)) : parentM;
      const sxOff = parseSvgLengthPt(aMap.get('x'));
      const syOff = parseSvgLengthPt(aMap.get('y'));
      if (sxOff !== 0 || syOff !== 0) {
        curM = mulMat(curM, [1, 0, 0, 1, sxOff, syOff]);
      }
      const nVb = aMap.get('viewbox');
      if (nVb) {
        const nvm = nVb.trim().match(
          /^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$/
        );
        if (nvm) {
          const vx = Number(nvm[1]), vy = Number(nvm[2]), vw = Number(nvm[3]), vh = Number(nvm[4]);
          if (vw > 0 && vh > 0) {
            const nw = (overrideW !== null && overrideW > 0) ? overrideW : parseSvgLengthPt(aMap.get('width'));
            const nh = (overrideH !== null && overrideH > 0) ? overrideH : parseSvgLengthPt(aMap.get('height'));
            if (nw > 0 && nh > 0) {
              curM = mulMat(curM, [nw / vw, 0, 0, nh / vh, 0, 0]);
            }
            if (vx !== 0 || vy !== 0) {
              curM = mulMat(curM, [1, 0, 0, 1, -vx, -vy]);
            }
          }
        }
      }
      return curM;
    };

    const wsRe = /[\s,]+/y;
    const cmdRe = /[MLHVCSQTAZmlhvcsqtaz]/y;
    const numRe = /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/y;
    const flagRe = /[01]/y;

    const includePathDBounds = (dStr, curM) => {
      if (!dStr) return;
      let pos = 0;
      const dLen = dStr.length;
      const skipWs = () => {
        wsRe.lastIndex = pos;
        const m = wsRe.exec(dStr);
        if (m) pos = wsRe.lastIndex;
      };
      const readNum = () => {
        skipWs();
        numRe.lastIndex = pos;
        const m = numRe.exec(dStr);
        if (!m) return null;
        pos = numRe.lastIndex;
        return Number(m[0]);
      };
      const readFlag = () => {
        skipWs();
        flagRe.lastIndex = pos;
        const m = flagRe.exec(dStr);
        if (!m) return null;
        pos = flagRe.lastIndex;
        return Number(m[0]);
      };

      const includeCubic = (bx, by, x1, y1, x2, y2, x3, y3) => {
        const [tx0, ty0] = applyMat(curM, bx, by);
        const [tx1, ty1] = applyMat(curM, x1, y1);
        const [tx2, ty2] = applyMat(curM, x2, y2);
        const [tx3, ty3] = applyMat(curM, x3, y3);
        includePt(tx0, ty0);
        includePt(tx3, ty3);
        for (const et of [...cubicExtremaT(tx0, tx1, tx2, tx3), ...cubicExtremaT(ty0, ty1, ty2, ty3)]) {
          includePt(evalCubic1D(tx0, tx1, tx2, tx3, et), evalCubic1D(ty0, ty1, ty2, ty3, et));
        }
      };
      const includeQuad = (bx, by, qx, qy, x2, y2) => {
        const [tx0, ty0] = applyMat(curM, bx, by);
        const [tqx, tqy] = applyMat(curM, qx, qy);
        const [tx2, ty2] = applyMat(curM, x2, y2);
        includePt(tx0, ty0);
        includePt(tx2, ty2);
        for (const et of [...quadExtremaT(tx0, tqx, tx2), ...quadExtremaT(ty0, tqy, ty2)]) {
          includePt(evalQuad1D(tx0, tqx, tx2, et), evalQuad1D(ty0, tqy, ty2, et));
        }
      };

      let cmd = '', prevCmd = '';
      let cx = 0, cy = 0, sx = 0, sy = 0;
      let lastC2x = 0, lastC2y = 0, lastQx = 0, lastQy = 0;
      while (pos < dLen) {
        skipWs();
        if (pos >= dLen) break;
        cmdRe.lastIndex = pos;
        const cm = cmdRe.exec(dStr);
        if (cm) {
          cmd = cm[0];
          pos = cmdRe.lastIndex;
          if (cmd === 'Z' || cmd === 'z') {
            cx = sx; cy = sy;
            prevCmd = cmd;
            cmd = '';
          }
          continue;
        }
        if (!cmd) {
          pos++;
          continue;
        }
        if (cmd === 'M' || cmd === 'L') {
          const x = readNum(), y = readNum();
          if (x === null || y === null) break;
          cx = x; cy = y;
          prevCmd = cmd;
          if (cmd === 'M') { sx = cx; sy = cy; cmd = 'L'; }
          const [tx, ty] = applyMat(curM, cx, cy);
          includePt(tx, ty);
        } else if (cmd === 'm' || cmd === 'l') {
          const dx = readNum(), dy = readNum();
          if (dx === null || dy === null) break;
          cx += dx; cy += dy;
          prevCmd = cmd;
          if (cmd === 'm') { sx = cx; sy = cy; cmd = 'l'; }
          const [tx, ty] = applyMat(curM, cx, cy);
          includePt(tx, ty);
        } else if (cmd === 'H' || cmd === 'h') {
          const v = readNum();
          if (v === null) break;
          cx = cmd === 'H' ? v : cx + v;
          prevCmd = cmd;
          const [tx, ty] = applyMat(curM, cx, cy);
          includePt(tx, ty);
        } else if (cmd === 'V' || cmd === 'v') {
          const v = readNum();
          if (v === null) break;
          cy = cmd === 'V' ? v : cy + v;
          prevCmd = cmd;
          const [tx, ty] = applyMat(curM, cx, cy);
          includePt(tx, ty);
        } else if (cmd === 'C' || cmd === 'c') {
          const x1r = readNum(), y1r = readNum(), x2r = readNum(), y2r = readNum(), x3r = readNum(), y3r = readNum();
          if (x3r === null || y3r === null) break;
          const bx = cx, by = cy;
          const x1 = cmd === 'c' ? bx + x1r : x1r;
          const y1 = cmd === 'c' ? by + y1r : y1r;
          const x2 = cmd === 'c' ? bx + x2r : x2r;
          const y2 = cmd === 'c' ? by + y2r : y2r;
          const x3 = cmd === 'c' ? bx + x3r : x3r;
          const y3 = cmd === 'c' ? by + y3r : y3r;
          includeCubic(bx, by, x1, y1, x2, y2, x3, y3);
          lastC2x = x2; lastC2y = y2;
          cx = x3; cy = y3;
          prevCmd = cmd;
        } else if (cmd === 'S' || cmd === 's') {
          const x2r = readNum(), y2r = readNum(), x3r = readNum(), y3r = readNum();
          if (x3r === null || y3r === null) break;
          const bx = cx, by = cy;
          const x1 = (prevCmd === 'C' || prevCmd === 'c' || prevCmd === 'S' || prevCmd === 's') ? 2 * bx - lastC2x : bx;
          const y1 = (prevCmd === 'C' || prevCmd === 'c' || prevCmd === 'S' || prevCmd === 's') ? 2 * by - lastC2y : by;
          const x2 = cmd === 's' ? bx + x2r : x2r;
          const y2 = cmd === 's' ? by + y2r : y2r;
          const x3 = cmd === 's' ? bx + x3r : x3r;
          const y3 = cmd === 's' ? by + y3r : y3r;
          includeCubic(bx, by, x1, y1, x2, y2, x3, y3);
          lastC2x = x2; lastC2y = y2;
          cx = x3; cy = y3;
          prevCmd = cmd;
        } else if (cmd === 'Q' || cmd === 'q') {
          const qxr = readNum(), qyr = readNum(), x2r = readNum(), y2r = readNum();
          if (x2r === null || y2r === null) break;
          const bx = cx, by = cy;
          const qx = cmd === 'q' ? bx + qxr : qxr;
          const qy = cmd === 'q' ? by + qyr : qyr;
          const x2 = cmd === 'q' ? bx + x2r : x2r;
          const y2 = cmd === 'q' ? by + y2r : y2r;
          includeQuad(bx, by, qx, qy, x2, y2);
          lastQx = qx; lastQy = qy;
          cx = x2; cy = y2;
          prevCmd = cmd;
        } else if (cmd === 'T' || cmd === 't') {
          const x2r = readNum(), y2r = readNum();
          if (x2r === null || y2r === null) break;
          const bx = cx, by = cy;
          const qx = (prevCmd === 'Q' || prevCmd === 'q' || prevCmd === 'T' || prevCmd === 't') ? 2 * bx - lastQx : bx;
          const qy = (prevCmd === 'Q' || prevCmd === 'q' || prevCmd === 'T' || prevCmd === 't') ? 2 * by - lastQy : by;
          const x2 = cmd === 't' ? bx + x2r : x2r;
          const y2 = cmd === 't' ? by + y2r : y2r;
          includeQuad(bx, by, qx, qy, x2, y2);
          lastQx = qx; lastQy = qy;
          cx = x2; cy = y2;
          prevCmd = cmd;
        } else if (cmd === 'A' || cmd === 'a') {
          const rx = readNum(), ry = readNum(), rot = readNum();
          const fa = readFlag(), fsFlag = readFlag();
          const xr = readNum(), yr = readNum();
          if (xr === null || yr === null || fa === null || fsFlag === null) break;
          const nx = cmd === 'a' ? cx + xr : xr;
          const ny = cmd === 'a' ? cy + yr : yr;
          includeArcBounds(includePt, curM, cx, cy, rx, ry, rot, fa, fsFlag, nx, ny);
          cx = nx; cy = ny;
          prevCmd = cmd;
        } else {
          pos++;
        }
      }
    };

    const walkBounds = (node, parentM, isRootSvg = false, useStack = new Set(), useDepth = 0, ovW = null, ovH = null) => {
      if (!node || nodeHiddenInDoc(node)) return;
      const tag = node.tag;
      if (!isRootSvg && SKIP_NON_RENDERED_TAGS.has(tag) && !(tag === 'symbol' && useDepth > 0)) return;
      const aMap = node.attrs;
      let curM;
      if (isRootSvg) {
        const trVal = aMap.get('transform');
        curM = trVal ? mulMat(parentM, parseTransformAttr(trVal)) : parentM;
      } else if (tag === 'svg' || tag === 'symbol') {
        curM = applyViewportMat(node, parentM, ovW, ovH);
      } else {
        const trVal = aMap.get('transform');
        curM = trVal ? mulMat(parentM, parseTransformAttr(trVal)) : parentM;
      }
      if (SHAPE_SVG_TAGS.has(tag)) {
        const dStr = shapeNodeToPathD(node);
        if (dStr) includePathDBounds(dStr, curM);
        return;
      }
      if (tag === 'use') {
        if (useDepth >= MAX_USE_DEPTH) return;
        const href = getUseHref(node);
        if (!href.startsWith('#')) return;
        const tid = href.slice(1).trim();
        if (!tid || useStack.has(tid)) return;
        const target = idMap.get(tid);
        if (!target) return;
        const ux = parseSvgLengthPt(aMap.get('x'));
        const uy = parseSvgLengthPt(aMap.get('y'));
        let uM = curM;
        if (ux !== 0 || uy !== 0) uM = mulMat(uM, [1, 0, 0, 1, ux, uy]);
        const uW = parseSvgLengthPt(aMap.get('width'));
        const uH = parseSvgLengthPt(aMap.get('height'));
        const nextStack = new Set(useStack);
        nextStack.add(tid);
        walkBounds(target, uM, false, nextStack, useDepth + 1, uW > 0 ? uW : null, uH > 0 ? uH : null);
        return;
      }
      for (const ch of node.children || []) {
        if (SKIP_NON_RENDERED_TAGS.has(ch.tag)) continue;
        walkBounds(ch, curM, false, useStack, useDepth);
      }
    };

    if (rootNode) {
      walkBounds(rootNode, [1, 0, 0, 1, 0, 0], true);
    }
    if (!Number.isFinite(minX) || !Number.isFinite(maxX)) {
      return { minX: 0, minY: 0, maxX: 0, maxY: 0, wPt: 0, hPt: 0 };
    }
    return { minX, minY, maxX, maxY, wPt: maxX - minX, hPt: maxY - minY };
  }

  const rootAttrs = parseXmlAttrs(rootSvgAttrs);
  const vbAttr = rootAttrs.get('viewbox') ?? null;
  const vm = vbAttr
    ? vbAttr.trim().match(/^0(?:\.0+)?[\s,]+0(?:\.0+)?[\s,]+([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$/)
    : null;
  const bbW = vm ? Number(vm[1]) : 0;
  const bbH = vm ? Number(vm[2]) : 0;
  const actualWMm = bbW * 25.4 / 72.0;
  const actualHMm = bbH * 25.4 / 72.0;
  const pathBounds = measureSvgPathBounds(rootSvgNode, svgIdMap);
  const geomWMm = pathBounds.wPt * 25.4 / 72.0;
  const geomHMm = pathBounds.hPt * 25.4 / 72.0;
  const rootWithinViewBox = Boolean(
    validBox(rootBox) &&
    rootBox.size.width > 0 &&
    rootBox.size.height > 0 &&
    rootBox.minX >= -0.25 &&
    rootBox.minY >= -0.25 &&
    rootBox.maxX <= bbW + 0.25 &&
    rootBox.maxY <= bbH + 0.25
  );
  const withinViewBox = Boolean(
    pathBounds.wPt > 0 &&
    pathBounds.hPt > 0 &&
    pathBounds.minX >= -0.25 &&
    pathBounds.minY >= -0.25 &&
    pathBounds.maxX <= bbW + 0.25 &&
    pathBounds.maxY <= bbH + 0.25 &&
    rootWithinViewBox
  );

  const wAttr = rootAttrs.get('width') ?? null;
  const hAttr = rootAttrs.get('height') ?? null;
  const mmDimRe = /^([+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)mm$/;
  const wm = wAttr ? wAttr.trim().match(mmDimRe) : null;
  const hm = hAttr ? hAttr.trim().match(mmDimRe) : null;
  const attrErrMm = (wm && hm)
    ? Math.max(Math.abs(Number(wm[1]) - actualWMm), Math.abs(Number(hm[1]) - actualHMm))
    : 999.0;
  const hasTargetDims = targetWMm !== null || targetHMm !== null;
  const targetErrMm = hasTargetDims
    ? (Number.isFinite(targetWMm) && Number.isFinite(targetHMm) && targetWMm > 0 && targetHMm > 0
      ? Math.max(Math.abs(actualWMm - targetWMm), Math.abs(actualHMm - targetHMm))
      : 999.0)
    : 0.0;
  // Validate BOTH transformed vector path bounds AND actual CriCanvas.wasm imported geometry bounds!
  const wasmGeomWMm = Math.max(wasmCanvasWPt, wasmRootWPt) * 25.4 / 72.0;
  const wasmGeomHMm = Math.max(wasmCanvasHPt, wasmRootHPt) * 25.4 / 72.0;
  const wasmErrMm = (wasmGeomWMm > 0 && wasmGeomHMm > 0)
    ? Math.max(Math.abs(wasmGeomWMm - actualWMm), Math.abs(wasmGeomHMm - actualHMm))
    : 999.0;
  const geomErrMm = withinViewBox
    ? Math.max(Math.abs(geomWMm - actualWMm), Math.abs(geomHMm - actualHMm), wasmErrMm)
    : 999.0;
  const scaleErrMm = Number(Math.max(attrErrMm, targetErrMm, geomErrMm).toFixed(3));

  const hasCricutNs = (rootAttrs.get('xmlns:cricut') ?? '').trim() === 'http://developer.cricut.com/schemas/svg/v1';
  const hasPaletteLockedAttr = ['1', 'true', 'yes'].includes(
    (rootAttrs.get('data-palette-locked') ?? '').trim().toLowerCase()
  );
  const strictDs = hasCricutNs || hasStrictFlag;
  const isPaletteLocked = hasPaletteLockedAttr || hasPaletteLockedFlag;
  const wMmEff = actualWMm > 0 ? actualWMm : (parseSvgLengthPt(wAttr) * 25.4 / 72.0);
  const hMmEff = actualHMm > 0 ? actualHMm : (parseSvgLengthPt(hAttr) * 25.4 / 72.0);
  const isCompactMono = Boolean(
    distinctCutHexes.size === 1 &&
    wMmEff > 0 &&
    hMmEff > 0 &&
    wMmEff <= 105.0 &&
    hMmEff <= 137.0 &&
    penCount === 0
  );

  const topLevelPanelItems = items.filter(
    (it) => (Number.isFinite(Number(it.nestedLevel)) ? Number(it.nestedLevel) : 0) === 0
  );
  const panelLayerNames = topLevelPanelItems.map((it) => (it.displayTitle ? it.displayTitle() : ''));
  let layerOrderOk = topLevelPanelItems.length > 0;
  let prevPanelLayerIdx = Infinity;
  for (const ttl of panelLayerNames) {
    const mL = String(ttl || '').match(/^L(\d{2,})_/);
    if (!mL) {
      layerOrderOk = false;
      break;
    }
    const curIdx = Number.parseInt(mL[1], 10);
    if (!(curIdx < prevPanelLayerIdx)) {
      layerOrderOk = false;
      break;
    }
    prevPanelLayerIdx = curIdx;
  }

  let unnamedCanvasItems = 0;
  let regularContainerCount = 0;
  let penBeforeCutOk = true;
  for (const it of items) {
    const ttl = (it.displayTitle ? it.displayTitle() : '').trim();
    if (!ttl) unnamedCanvasItems++;
    const itemType = it.type?.type || '';
    if (itemType === 'regular' || (itemType !== 'attached' && (it.childCount || 0) > 0)) {
      regularContainerCount++;
    }
    if (itemType === 'attached') {
      const ch = childrenByParentId.get(it.id) || [];
      const penIdxs = [];
      const cutIdxs = [];
      ch.forEach((cItem, cIdx) => {
        const cTitle = cItem.displayTitle ? cItem.displayTitle() : '';
        const isPenChild = cTitle.includes('_Pen_') || drawGroupIds.has(cTitle);
        if (isPenChild) penIdxs.push(cIdx);
        else cutIdxs.push(cIdx);
      });
      if (penIdxs.length === 0 || cutIdxs.length !== 1 || Math.max(...penIdxs) >= Math.min(...cutIdxs)) {
        penBeforeCutOk = false;
      }
    }
  }

  const layerMixingCount = (isCompactMono || isPaletteLocked) ? 0 : rawMatMixingCount;
  const dsContractOk = !strictDs || Boolean(
    layerOrderOk &&
    penBeforeCutOk &&
    unnamedCanvasItems === 0 &&
    regularContainerCount === 0 &&
    layerMixingCount === 0
  );

  const expectedMatItems = cutLayersCount + penCount;
  const missingMatItems = Math.max(0, expectedMatItems - matPlacedItems);
  const ghostLayerCount = Math.max(zeroBoundsCutCount, rawHiddenCutCount, missingMatItems);
  const pass = Boolean(
    layoutSuccess &&
    allFit &&
    maxGeomWPt <= 594.01 &&
    maxGeomHPt <= 774.01 &&
    withinViewBox &&
    bbW > 0 &&
    bbH > 0 &&
    cutLayersCount > 0 &&
    ghostLayerCount === 0 &&
    matPlacedItems === expectedMatItems &&
    svgBytes <= SVG_MAX_BYTES &&
    malformedPenCount === 0 &&
    duplicateLayerIds.size === 0 &&
    penCount >= expectPen &&
    penPaired === penCount &&
    penAttachedOnMat === penCount &&
    scaleErrMm <= 0.05 &&
    nativeValidationBlockingCount === 0 &&
    mfgDrawNibMismatches === 0 &&
    dsContractOk
  );

  console.log(JSON.stringify({
    pass,
    svg_path: svgPath,
    machine: 'Cricut Joy Xtra',
    mat_id: 'MARSMAT85X11',
    layout_result: layoutSuccess ? 'success' : layoutStr,
    w_pt: Number(bbW.toFixed(2)),
    h_pt: Number(bbH.toFixed(2)),
    geom_w_pt: Number(pathBounds.wPt.toFixed(2)),
    geom_h_pt: Number(pathBounds.hPt.toFixed(2)),
    max_mat_w_pt: Number(maxGeomWPt.toFixed(2)),
    max_mat_h_pt: Number(maxGeomHPt.toFixed(2)),
    mat_headroom_w_pt: Number((594.0 - maxGeomWPt).toFixed(2)),
    mat_headroom_h_pt: Number((774.0 - maxGeomHPt).toFixed(2)),
    layers: cutLayersCount,
    mats: comp.mats.length,
    mat_items: matPlacedItems,
    ghost_layer_count: ghostLayerCount,
    pen: penCount,
    pen_paired: penPaired,
    pen_attached_on_mat: penAttachedOnMat,
    malformed_pen: malformedPenCount,
    duplicate_layer_ids: Array.from(duplicateLayerIds).sort(),
    scale_err_mm: scaleErrMm,
    svg_bytes: svgBytes,
    svg_kb: svgKb,
    strict_ds: strictDs,
    palette_locked: isPaletteLocked,
    is_compact_mono: isCompactMono,
    layer_order_ok: layerOrderOk,
    pen_before_cut_ok: penBeforeCutOk,
    unnamed_canvas_items: unnamedCanvasItems,
    regular_container_count: regularContainerCount,
    panel_layer_names: panelLayerNames,
    mat_layer_groups: matLayerGroups,
    layer_mixing_count: layerMixingCount,
    native_validation_errors: nativeValidationErrors,
    native_validation_error_count: nativeValidationErrors.length,
    mfg_packages_count: mfgPackagesCount,
    mfg_cut_packages: mfgCutPackages,
    mfg_draw_packages: mfgDrawPackages,
    mfg_draw_nib_sizes_mm: mfgDrawNibSizesMm,
    mfg_draw_nib_mismatches: mfgDrawNibMismatches,
    mfg_cut_order_total_holes: mfgCutOrderTotalHoles,
    mfg_cut_order_outer_before_inner_sheets: mfgCutOrderOuterBeforeInnerSheets,
    mfg_cut_order_outer_before_inner_holes: mfgCutOrderOuterBeforeInnerHoles,
    mfg_cut_order_inner_first_pct: mfgCutOrderInnerFirstPct,
  }));
  process.exit(pass ? 0 : 1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
