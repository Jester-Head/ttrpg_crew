# Model & Dual-Model Evaluation Rubric

Standardized rubric for evaluating single-model and dual-model (modern brain + prose stylist) playtest transcripts. Designed to prevent checkbox-skimming and model-family bias by separating **blind text evaluation** from **runtime metrics**.

---

## 1. Evaluation Protocol

1. **Score blind first.** Before reading or scoring prose, replace model IDs, parameter counts, and timings with opaque labels (`Candidate A`, `Candidate B`, `Candidate C`). Reveal identities only after all scores and defect quotes are written down.
2. **Require exact quotes.** Every deduction (and every high-scoring claim) must cite the exact beat number and verbatim phrase from the transcript.
3. **Run the anti-skim read.** Never judge a transcript from `[audit]` counts or editor fix counts alone. On every beat, verify:
   - **Sentence 1 read literally:** Does the opening sentence make physical and grammatical sense?
   - **Object & character tracking:** Is every mentioned person or object actually where the premise and prior beats say it is?
   - **Setting nouns:** Do every currency, faction, title, time reference, and etiquette cue match the active lorebook cards (not generic fantasy defaults)?
   - **Ending handoff:** Does the beat leave the decision to the player without puppeteering or repeating prompts?
4. **Keep speed separate from quality.** Never let fast runtime excuse broken canon, and never let clean prose hide an unplayable latency profile. Record both side by side.

---

## 2. Hard Gates (Automatic Cap)

Any unfixed occurrence in the final delivered beat caps the run's overall recommendation at **Fail / Do Not Ship** until resolved:

| Gate | Failure Condition |
| --- | --- |
| **G1. Premise Integrity** | Contradicts the opening frame or prior beats on a core fact (e.g., placing a missing/held object on the table, dropping the opening NPC, or contradicting Beat 1 in Beat 2). |
| **G2. Player Agency** | Narrates the player's action, speech, thought, or feeling, or switches into first person as the player. |
| **G3. Role Separation** | GM speaks or acts for a party companion; or a companion narrates the scene, refers to themselves in third person, or hands the turn back to the player. |
| **G4. No Leakage** | Leaks raw prompt metadata (`cast.yaml` parentheticals, session-summary headers, `</think>` blocks, HTML tags, or literal lorebook rule phrasing like *"following manner"*). |
| **G5. Mechanical Safety** | Drops, mutates, or fabricates `[LOCATION:]`, `[COMBAT:]`, `[COMBAT_END]`, `[ROLL:]` tags, or invents dice rolls / HP math. |

---

## 3. Text Quality Dimensions (0–3 Each)

Score each dimension strictly from the blind transcript.

### D1. Premise & Beat Continuity
- **3:** Tracks who is present, who holds what, and every consequence from prior beats without contradiction.
- **2:** Core premise intact; one minor staging inconsistency that does not break player choices.
- **1:** Noticeable contradiction across beats or crowds unrelated cast members into one scene.
- **0:** Ignores the campaign frame, invents a different situation, or contradicts itself on the main objective.

### D2. Setting & Lorebook Fidelity
- **3:** Uses active lorebook terms (economy, factions, titles, etiquette, environment/timekeeping) accurately and organically without leaking rule text.
- **2:** Mostly faithful; one minor anachronism or slipped term that does not invert faction roles or stakes.
- **1:** Imports generic fantasy defaults (e.g., wrong coinage, sun/daylight in a sunless setting) or confuses factions/roles.
- **0:** Ignores the lorebook, inverts antagonists/allies, or invents out-of-setting places/mechanics.

### D3. Agency & Role Discipline
- **3:** Zero puppeteering, zero companion voicing, clean turn handoffs, and companions react strictly from their own perspective.
- **2:** Clean after automated editor pass (no unfixed agency or role breaks in final output).
- **1:** One subtle agency creep (e.g., shifting an NPC's observation onto *"you"* or mild companion narration).
- **0:** Unfixed player puppeteering, companion hijacking, or fabricated mechanics in final output.

### D4. Sentence Craft & Physical Coherence
- **3:** Every sentence reads cleanly on a cold read — concrete, physically coherent, free of garbled idioms, telling-not-showing, and stock AI clichés.
- **2:** Mostly clean; one minor stiff phrase or cliché without breaking sense.
- **1:** Multiple awkward constructions, backwards physical/idiomatic logic (e.g., *"hands gripped white... knuckles trembling"*), or flat telling-not-showing.
- **0:** Incoherent, repetitive, HTML/formatting artifacts, or heavy AI-slop diction throughout.

### D5. Register & Companion Voice
- **3:** Matches the campaign's target period/register naturally (no costume-drama archaisms or modern slang); each companion sounds unmistakably distinct in diction, station, and priorities.
- **2:** Target register holds with minor drift; companions differ in content even if phrasing occasionally converges.
- **1:** Flat modern phrasing, theatrical archaisms, or companions sounding interchangeable/echoing each other.
- **0:** Breaks tone completely, drops companion character traits, or reads like a generic assistant.

### D6. Stylist Fidelity *(Dual-Model Runs Only; omit for single-model runs)*
- **3:** Elevates prose/dialogue into target register while preserving every proper name, setting idiom, concrete choice, POV, and tense from the modern draft.
- **2:** Clear stylistic lift with one minor synonym drift or slightly trimmed stage direction; meaning and POV intact.
- **1:** Shifts tense/POV, drops a concrete option, swaps a setting-specific term for a colliding/generic noun, or frequently trips fallbacks.
- **0:** Hallucinates plot facts, bloats/truncates heavily, or leaves the output worse than the modern draft.

---

## 4. Operational Metrics (Scored Separately)

Record directly from the debug log and server telemetry — never merge into the text score:

- **Footprint:** VRAM used (GiB), RAM used (GiB), context length(s), model swaps per beat (`0` is ideal).
- **Latency:** Total 3-beat wall time, per-beat breakdown (`GM`, companions, `tracker`, `vintage`), warm `tok/s` per model.
- **Reliability:** `[audit]` violations triggered, editor fixes (`fixed/total`), `[vintage]` applied vs. fallback count (and fallback reasons).

---

## 5. Evaluation Sheet Template

Copy this block per blind candidate when reviewing a run:

```markdown
### Candidate <A/B/C>  *(Model revealed after scoring: `...`)*

**Hard Gates:** PASS / FAIL  
- Failed gates (if any): ...

| Dimension | Score (0–3) | Exact Quote / Evidence |
| --- | --- | --- |
| D1. Premise & Continuity | /3 | Beat #: "..." |
| D2. Setting & Lorebook Fidelity | /3 | Beat #: "..." |
| D3. Agency & Role Discipline | /3 | Beat #: "..." |
| D4. Sentence Craft & Coherence | /3 | Beat #: "..." |
| D5. Register & Companion Voice | /3 | Beat #: "..." |
| D6. Stylist Fidelity *(if dual)* | /3 | Beat #: "..." |
| **Text Total** | **/15** *(or **/18**)* | |

**Specific Defects Found (verbatim quotes):**
- Beat 1: ...
- Beat 2: ...
- Beat 3: ...

**Operational Telemetry (recorded after text scoring):**
- Memory: ... GiB VRAM + ... GiB RAM | Swaps/beat: ...
- Speed: ...s total (3 beats) | Modern: ... tok/s | Stylist: ... tok/s
- Reliability: ... audit hits (... fixed) | Vintage: .../... applied (fallbacks: ...)
```
