# Mini Agentic RAG Assistant — Evaluation & Report

## Part E: Retriever Evaluation

### 1. Hit Rate by Chunk Size and Overlap

| `chunk_size / overlap` | Number of chunks | `hit@1` | `hit@3` |
| --- | --- | --- | --- |
| `20 / 5` | 37 | 0.70 | 0.90 |
| `40 / 10` | 20 | 0.80 | 0.80 |
| `60 / 15` | 13 | 0.80 | 1.00 |
| `150 / 30` | 6 | 0.80 | 1.00 |

### 2. Miss Analysis at `k = 1` (Default Settings: `60 / 15`)

Two of the ten questions in `eval_set.json` miss at `k = 1`:

1. **Question:** *"What ID do I need for a domestic flight?"* (Expected: `checkin.md`, Ranked 1st: `refunds.md`)
   - **Why TF-IDF ranked the wrong file first:** `checkin.md` uses the specific words *"CNIC"*, *"passport"*, and plural *"flights"* rather than *"ID"* or singular *"flight"*, so TF-IDF only matches *"domestic"*. Meanwhile, `refunds.md` contains *"flight"* twice in a single chunk, giving it a higher cosine similarity (`0.2087` vs. `0.1614` for `checkin.md`).

2. **Question:** *"Can my dog sit with me in the cabin?"* (Expected: `pets.md`, Ranked 1st: `baggage.md`)
   - **Why TF-IDF ranked the wrong file first:** `pets.md` uses plural *"dogs"* rather than singular *"dog"*, so unlemmatized TF-IDF fails to match *"dog"* and both documents only overlap with the query on *"cabin"*. Because *"cabin"* appears twice in the `baggage.md` chunk (*"Cabin baggage..."* and *"Cabin bags..."*), `baggage.md` edges out `pets.md` (`0.2174` vs. `0.2106`).

### 3. Proposed Improvement and Cost

- **Proposed change:** Replace (or combine) TF-IDF with **dense semantic embeddings** (e.g., a sentence-transformer model) — or at minimum add **lemmatization + domain synonyms** — so singular/plural forms (`dog`/`dogs`, `flight`/`flights`) and synonyms (`ID` ↔ `CNIC`/`passport`) match by meaning rather than exact surface spelling.
- **Cost:** Dense embeddings require loading a neural model (higher memory, CPU/GPU compute, and latency, or paid/rate-limited embedding API calls), while lemmatization and synonym lists require extra preprocessing code and manual maintenance as policies grow.

---

## Part F: Short Questions

### 1. Why can the agent give a correct number for the 28 kg bag question when plain RAG may not?
Plain RAG retrieves policy chunks once and relies on the LLM to perform arithmetic in its head from text, which often leads to calculation mistakes or skipped steps. In contrast, the agent follows a think–act–observe loop: it first calls `search` to find the Economy allowance (`23 kg`) and excess fee (`PKR 1,500/kg`) in `baggage.md`, and then explicitly calls the `calculator` tool with `(28 - 23) * 1500`. Because Python's AST-based `calculator()` computes the exact arithmetic and feeds `7500` back as an observation, the agent grounds its final answer in a verified tool result rather than mental math.

### 2. What should happen for *"Does Ravi Skyways serve vegetarian meals?"* Which line of code makes that happen in plain RAG, and in the agent?
Because none of the six policy files mention meals or vegetarian food, both systems should refuse to invent an answer and reply `"I don't know"` (or state that the policy documents do not contain that information). In plain RAG, `build_prompt()` enforces this via the instruction line: `'If the context does not contain the answer, reply: I don\'t know.'`. In the agent, `AGENT_INSTRUCTIONS` enforces grounding via `'Rules: search before stating any policy fact.'` together with the `search` observation returned in `run_agent()`, which shows no meal policy exists before the LLM emits `final_answer`.

### 3. Name one tool you would add for a real airline, and one rule you would put on it so the agent cannot cause harm.
I would add a `cancel_booking` tool that looks up a passenger's PNR and calculates or processes a ticket cancellation according to the rules in `refunds.md`. Because cancelling a flight is an irreversible action with real financial consequences, the agent should never be allowed to execute it silently on its own. To prevent harm, I would enforce a strict human-in-the-loop confirmation rule: the tool must first return a dry-run summary showing the booking details, cancellation fee, and refund amount. It should only commit the cancellation after the customer is authenticated and explicitly confirms the exact action.

### 4. Why do the graded tests use a fake LLM (`ScriptedLLM`) instead of a real one? Give two reasons.
First, `ScriptedLLM` makes the test suite completely deterministic and reproducible. A real LLM can vary its wording, JSON formatting, or chosen search queries from run to run, whereas `ScriptedLLM` returns exact pre-defined strings so the tests reliably verify our parsing, loop control, and error-recovery logic. Second, using a fake LLM removes external API dependencies, cost, and rate limits. All 13 graded tests can run offline in a few seconds without needing an API key or risking failures from network errors or server load.
