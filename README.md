[![Memory Systems Challenge](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/Tidaksukasatir/memory-systems/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/Tidaksukasatir/memory-systems/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

# Memory Systems Challenge — eligibility-filtered BM25 retrieval

A memory retrieval system for the [memeval](https://github.com/bqx619/memory-eval)
protocol, entered in the Memory Systems Challenge on
[make.fun](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7).
One file in (`/input/<id>.in`), one file out (`/output/<id>.out`): a ranked list
of up to 10 evidence ids, or `[]` when nothing supports the query.

## Method

1. **Eligibility filter** — the gold rule from the rules: an event can be cited
   only when it is the asking user's own, not superseded/archived, not resolved,
   not an open question, not pinned, not `user:universal` scope, and its scope
   shares a domain with the query's scope (no scope = every scope). All 68 gold
   ids of the 77 public dev cases pass this filter.
2. **BM25** (k1=1.2, b=0.75) over the eligible events. A document is its content
   plus its `canonical_name` and `aliases`; matches on the canonical name or an
   alias count 2.5× (alias resolution: queries often name a belief by an alias,
   e.g. "GHA" for GitHub Actions).
3. **Stopword removal** on the query — words such as "any" otherwise match junk
   ("any open questions?" matched the word "any" inside "no implicit any").
4. **Fuzzy fallback** — a query token with no exact match may match the single
   best vocabulary token within Damerau distance 1 (covers the "typsecript"
   transposition) or by prefix with length difference ≤ 3 (covers "mongod" for
   "mongodb"), at half weight.
5. **Empty decision** — answer `[]` unless the top score is ≥ 3.0, or the top
   event scores ≥ 1.0 while matching an alias/canonical name AND at least two
   distinct query tokens.

Node 22, standard library only. No network, no model, fully deterministic.

## Results

Dev phase (77 public cases, graded with the kit's own checker):

- **This entry: 73/77 cases passed, 96/100 points**
- Plain BM25, no eligibility filter: 48/77, 64 points
- House baselines on the hidden suite (from the rules): `null` 27, `recent` 25,
  `bm25` 65 — so this entry beats the BM25 baseline by a wide margin on the
  public suite. The hidden score will differ (different episodes), but the
  same generator and categories produce both suites.

## Run

```sh
node main.ts /input/dev-001.in /output/dev-001.out
# or with no arguments: reads the single *.in in /input, writes /output/<id>.out
node main.ts
```

## Files

- `main.ts` — the whole system (entrypoint)
- `LICENSE` — MIT
