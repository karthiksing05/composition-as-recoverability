# Appendix cleanup brief (2026-12-04)

The author called the paper "very AI-sloppy, sort of all over the place" and asked for cleanup and conciseness.
The 7-page body (icml2027/main.tex, abstract through Conclusion) is already rewritten: read it first, it is the
reference for terms and tone. Each appendix part must now match it.

## The reframe (applies everywhere)
- Strong compositionality is DEFINED by the transplant (Definition 2, "Transplant and strong compositionality"):
  write a part's state at a site fixed by the role into another whole; success = the system's OWN output treats it as
  that part in that role, in every phrasing. A probe that recovers parts says nothing about whether the system uses them.
- Recoverability kappa is only a DIAGNOSTIC of where a state keeps its parts (Appendix D, "Recoverability, a
  diagnostic"). Never call kappa a test, measure or heuristic of strong compositionality; never say kappa "isolates"
  the strong form. A high kappa means "the state keeps the parts", nothing more.
- Reuse (an update reaching the part in wholes whose surface was never taught) is a separate registered test of a
  predicted consequence, Section 7, results pending. Do not describe it as part of the definition.

## Terminology map
- "one-role edit", "the edit", "edit" (of a state) -> "transplant" (keep "edit" only where the text means editing a
  prompt or a file).
- "binding locus" -> "where the state keeps the parts" (or "where parts are kept").
- "operator fixed in advance" -> "site fixed in advance".
- "through the noun chosen by meaning" / "oracle" (for LM transplants) -> "at the noun that a parser picks by meaning".
- "strongly compositional" when it means "kappa is high" -> "keeps its parts" / "the state keeps the parts".
- "PARTS-BACK" -> "the three toy formats" (Appendix "Shared role codes in three toy formats").
- "frontier systems" (toy formats) -> "the trained networks".
- "weak form" / "strong form" stay.

## Prose rules (hard; the author checks these)
- Active voice. Causal "since" -> "because".
- Never: "rather than"; "X, not Y" contrasts; "we did not"; clefts ("It is X that ..."); "what"-clauses used as nouns
  ("what benchmarks test"); summary closers ("In short", "Overall", "Together, these ..."); self-answered questions;
  the words "rung", "affine", "fresh", "familiar", "well", "poorly".
- One claim per paragraph. Lead with the claim, then the evidence. No restating the same definition or result in
  several places: say it once and point to it.
- Numbers only where they carry the argument; keep every number that some claim rests on. Ranges as 0.12--0.23.
- No round history or lab-notebook narration ("we first tried", "round 13", "E62"); keep every disclosure of
  deviations, amendments and failed registered predictions, stated plainly once.
- No bold run-in headers that only restate the next sentence; a bold header names the claim of its paragraph.

## Concision target
Cut 25-40% of words in each prose part without dropping any result, number that a claim rests on, disclosure,
\label, \ref target, figure, table or equation. Proofs and definitions: change terminology only; never alter math.

## Mechanics
- Keep every \label exactly (other parts and the body reference them). Do not rename files.
- Do not build the paper (another agent may be editing other parts; the coordinator builds). Check your LaTeX by eye:
  balanced braces and environments, escaped %, & only inside tables.
- Edit only the files assigned to you. Do not commit or push.
- Shared login node: no python, no recursive grep/find (rg is not installed; /bin/grep on explicit files), check sizes
  with wc before reading big files.
