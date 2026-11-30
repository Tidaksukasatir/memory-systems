// Memory Systems Challenge — retrieval entry (Node 22, standard library only).
//
// Method: eligibility-filtered BM25 with alias boosting, Damerau-1 / prefix fuzzy
// matching, and a two-tier empty-result decision. No network, no model, fully
// deterministic (same input bytes -> same output bytes).
//
// Pipeline per case:
//   1. Eligibility filter — the gold rule from RULES.txt. An event can be cited
//      only when it is the asking user's own, not superseded/archived, not
//      resolved, not an open question, not pinned, not user:universal scope,
//      and its scope shares a domain with the query's scope (no scope = every
//      scope). All 68 gold ids of the 77 public dev cases pass this filter.
//   2. BM25 (k1=1.2, b=0.75) over the eligible events. A document is its
//      content plus its canonical_name and aliases; matches on the canonical
//      name or an alias count 2.5x (alias resolution: the query often names a
//      belief by an alias, e.g. "GHA" for GitHub Actions).
//   3. Query tokens are lowercased alphanumerics with English stopwords
//      removed (stopwords such as "any" otherwise match junk: "any open
//      questions?" matched the word "any" inside "no implicit any").
//   4. Fuzzy fallback: a query token with no exact match may match the single
//      best vocabulary token within Damerau distance 1 (covers the "typsecript"
//      transposition) or by prefix with length difference <= 3 (covers "mongod"
//      for "mongodb"), at half weight.
//   5. Empty decision: answer [] unless the top score is >= 3.0, or the top
//      event scores >= 1.0 while matching an alias/canonical name AND at
//      least two distinct query tokens (a weak but corroborated hit, e.g. the
//      "viewpoint"/POV case). Otherwise return the top 10 events with score > 0.
//
// Dev results (77 public cases, kit checker): 73 passed, 96/100 points.
// House baselines on the hidden suite for reference: null 27, recent 25,
// bm25 65. This entry's dev score is not the hidden score, but the same
// generator and categories produce both suites.
//
// Invocation: the grader mounts /input (one <id>.in) and /output. This program
// also accepts explicit paths: `node main.ts <input> [<output>]` or, as the
// checker calls it, `node main.ts <input> <expected> <output>` (the middle
// argument is ignored). With no arguments it reads the single *.in file in
// /input (or $MAKEFUN_INPUT_DIR) and writes /output/<id>.out
// (or $MAKEFUN_OUTPUT_DIR/<id>.out).

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

// ---- constants (tuned on the 77 public dev cases; see STATE.md) ----
const K1 = 1.2;
const B = 0.75;
const ALIAS_WEIGHT = 2.5;
const FUZZY_WEIGHT = 0.5;
const TOP_THRESHOLD = 3.0;
const LOW_THRESHOLD = 1.0;
const TOP_K = 10;

const STOPWORDS = new Set(
  ('a an the is are was were be been being do does did will would shall should ' +
    'can could may might must i me my we our you your he she it its they them ' +
    'his her their this that these those there here what which who whom whose ' +
    'when where why how and or but if then else for of to in on at by with from ' +
    'as about into over under after before between through during give get got ' +
    'make take say tell see know think feel want need like just so very really ' +
    'much more most some any no not am').split(' '),
);

type Attributes = {
  scope?: string[];
  type?: string;
  canonical_name?: string | null;
  aliases?: string[] | null;
  epistemic_status?: string | null;
  pinned?: boolean | null;
  superseded_by?: string[] | null;
  resolved_at?: string | null;
  user_edited?: boolean | null;
  participants?: string[] | null;
  speaker?: string | null;
};

type Evt = {
  id: string;
  owner: string;
  sequence: number;
  role: string;
  content: string;
  session_id: string;
  attributes?: Attributes | null;
};

type CaseInput = {
  events: Evt[];
  request: {
    query: string;
    user: string;
    scope?: string[];
    budget?: { top_k?: number; max_context_chars?: number };
    query_invocation_id?: string;
    output_format?: string;
  };
};

function tokens(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
}

function queryTokens(query: string): string[] {
  return tokens(query).filter((t) => !STOPWORDS.has(t));
}

// ---- eligibility: the gold rule (RULES.txt, "Which events are evidence") ----
function isEligible(e: Evt, user: string, queryScope: string[]): boolean {
  if (e.owner !== user) return false;
  const a = e.attributes ?? {};
  if (a.epistemic_status === 'superseded' || a.epistemic_status === 'archived') return false;
  if (a.superseded_by && a.superseded_by.length > 0) return false;
  if (a.resolved_at) return false;
  if (a.type === 'open_question') return false;
  if (a.pinned) return false;
  const scope = a.scope ?? [];
  if (scope.includes('user:universal')) return false;
  if (queryScope.length > 0 && scope.length > 0 && !scope.some((s) => queryScope.includes(s))) return false;
  return true;
}

// ---- Damerau distance <= 1 (substitution, insertion, deletion, adjacent transposition) ----
function damerau1(a: string, b: string): boolean {
  if (a === b) return true;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  if (la === lb) {
    const diff: number[] = [];
    for (let i = 0; i < la; i++) if (a[i] !== b[i]) diff.push(i);
    if (diff.length <= 1) return true;
    return (
      diff.length === 2 &&
      diff[1] === diff[0] + 1 &&
      a[diff[0]] === b[diff[1]] &&
      a[diff[1]] === b[diff[0]]
    );
  }
  const [short, long] = la < lb ? [a, b] : [b, a];
  let i = 0;
  let j = 0;
  let skipped = 0;
  while (i < short.length && j < long.length) {
    if (short[i] === long[j]) {
      i++;
      j++;
    } else {
      j++;
      skipped++;
      if (skipped > 1) return false;
    }
  }
  return true;
}

function fuzzyMatch(queryTok: string, vocabTok: string): boolean {
  if (vocabTok.startsWith(queryTok) || queryTok.startsWith(vocabTok)) {
    return Math.abs(vocabTok.length - queryTok.length) <= 3;
  }
  return damerau1(queryTok, vocabTok);
}

// ---- scoring ----
type DocParts = { content: string[]; canon: string[]; alias: string[] };

function docParts(e: Evt): DocParts {
  const a = e.attributes ?? {};
  const alias: string[] = [];
  for (const al of a.aliases ?? []) alias.push(...tokens(al));
  return {
    content: tokens(e.content ?? ''),
    canon: tokens(a.canonical_name ?? ''),
    alias,
  };
}

type Scored = { id: string; score: number; aliasHit: boolean; nTok: number; sequence: number };

function retrieve(input: CaseInput): string[] {
  const req = input.request;
  const qt = [...new Set(queryTokens(req.query ?? ''))];
  const queryScope = req.scope ?? [];
  const topK = req.budget?.top_k ?? TOP_K;
  const eligible = input.events.filter((e) => isEligible(e, req.user, queryScope));
  if (qt.length === 0 || eligible.length === 0) return [];

  const parts = eligible.map(docParts);
  const vocab = new Set<string>();
  for (const p of parts) for (const t of [...p.content, ...p.canon, ...p.alias]) vocab.add(t);

  const n = parts.length;
  const df = new Map<string, number>();
  for (const p of parts) {
    for (const t of new Set([...p.content, ...p.canon, ...p.alias])) {
      df.set(t, (df.get(t) ?? 0) + 1);
    }
  }
  const avgDl = parts.reduce((s, p) => s + p.content.length + p.canon.length + p.alias.length, 0) / n;

  const scored: Scored[] = parts.map((p, idx) => {
    const tf = new Map<string, number>();
    const tfc = new Map<string, number>();
    const tfa = new Map<string, number>();
    for (const t of p.content) tf.set(t, (tf.get(t) ?? 0) + 1);
    for (const t of p.canon) tfc.set(t, (tfc.get(t) ?? 0) + 1);
    for (const t of p.alias) tfa.set(t, (tfa.get(t) ?? 0) + 1);
    const dl = p.content.length + p.canon.length + p.alias.length;
    const norm = K1 * (1 - B + (B * dl) / avgDl);
    let score = 0;
    let aliasHit = false;
    let nTok = 0;
    for (const t of qt) {
      const dfT = df.get(t) ?? 0;
      const idf = Math.log(1 + (n - dfT + 0.5) / (dfT + 0.5));
      const f = (tf.get(t) ?? 0) + ALIAS_WEIGHT * (tfc.get(t) ?? 0) + ALIAS_WEIGHT * (tfa.get(t) ?? 0);
      if (f > 0) {
        score += (idf * f * (K1 + 1)) / (f + norm);
        nTok++;
        if ((tfc.get(t) ?? 0) > 0 || (tfa.get(t) ?? 0) > 0) aliasHit = true;
        continue;
      }
      // Fuzzy fallback: single best vocabulary token (exact-match terms already handled).
      let best: { value: number; alias: boolean } | null = null;
      for (const v of vocab) {
        if (!fuzzyMatch(t, v)) continue;
        const fv = (tf.get(v) ?? 0) + ALIAS_WEIGHT * (tfc.get(v) ?? 0) + ALIAS_WEIGHT * (tfa.get(v) ?? 0);
        if (fv <= 0) continue;
        const dfV = df.get(v) ?? 0;
        const idfV = Math.log(1 + (n - dfV + 0.5) / (dfV + 0.5));
        const cand = (FUZZY_WEIGHT * idfV * fv * (K1 + 1)) / (fv + norm);
        const isAlias = (tfc.get(v) ?? 0) > 0 || (tfa.get(v) ?? 0) > 0;
        if (best === null || cand > best.value) best = { value: cand, alias: isAlias };
      }
      if (best !== null) {
        score += best.value;
        nTok++;
        if (best.alias) aliasHit = true;
      }
    }
    return { id: eligible[idx].id, score, aliasHit, nTok, sequence: eligible[idx].sequence };
  });

  // Rank best first; sequence breaks ties so the output is fully deterministic.
  scored.sort((a, b) => b.score - a.score || a.sequence - b.sequence);
  const top = scored[0];
  if (!top || top.score <= 0) return [];
  const emit =
    top.score >= TOP_THRESHOLD || (top.score >= LOW_THRESHOLD && top.aliasHit && top.nTok >= 2);
  if (!emit) return [];
  return scored.filter((s) => s.score > 0).slice(0, topK).map((s) => s.id);
}

// ---- IO: explicit paths, or the mounted /input + /output directories ----
function main(): void {
  const args = process.argv.slice(2);
  let inputPath: string;
  let outputPath: string;
  if (args.length >= 3) {
    // Checker-style call: node main.ts <input> <expected> <output> (expected ignored).
    [inputPath, , outputPath] = args as [string, string, string];
  } else if (args.length === 2) {
    [inputPath, outputPath] = args as [string, string];
  } else if (args.length === 1) {
    inputPath = args[0];
    const id = basename(inputPath).replace(/\.in$/, '');
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
    mkdirSync(outDir, { recursive: true });
    outputPath = join(outDir, `${id}.out`);
  } else {
    const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
    const inFiles = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
    if (inFiles.length === 0) throw new Error(`no .in file in ${inDir}`);
    inputPath = join(inDir, inFiles[0]);
    const id = inFiles[0].replace(/\.in$/, '');
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
    mkdirSync(outDir, { recursive: true });
    outputPath = join(outDir, `${id}.out`);
  }
  const input = JSON.parse(readFileSync(inputPath, 'utf8')) as CaseInput;
  // Fail loudly on a malformed case instead of crashing inside retrieve()
  // with a bare TypeError (e.g. events.filter on a non-array).
  if (!Array.isArray((input as CaseInput).events) || typeof (input as CaseInput).request !== 'object' || (input as CaseInput).request === null) {
    throw new Error(`main.ts: malformed input ${inputPath}: expected { events: [...], request: {...} }`);
  }
  const out = retrieve(input);
  mkdirSync(join(outputPath, '..'), { recursive: true });
  writeFileSync(outputPath, JSON.stringify(out));
}

main();
