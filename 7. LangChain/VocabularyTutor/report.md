# Scenario 5 — Vocabulary Tutor

## Part E — Live Gemini run

````text
Model: gemini-3.1-flash-lite

======================================================================
Q1: List the first three Datamuse synonyms for resilient in API order with their raw scores.
  -> call get_synonyms({'word': 'resilient'})
  <- bouncy (score 1001)
     elastic (score 1000)
     live (score 999)
     lively (score 998)
     spirited (score 997)
ANSWER: The first three synonyms for "resilient" provided by the API, along with their raw scores, are:

1. **bouncy** (1001)
2. **elastic** (1000)
3. **live** (999)

======================================================================
Q2: Teach me resilient in the context of a person recovering from setbacks. Give the meaning, discuss three synonym candidates and then quiz me.
  -> call get_meanings({'word': 'resilient'})
  <- adjective: (of objects or substances) Returning quickly to original shape after force is applied; elastic.
     adjective: (organisms or people, of systems) Returning quickly to normal after damaging events or conditions.
  -> call get_synonyms({'word': 'resilient'})
  <- bouncy (score 1001)
     elastic (score 1000)
     live (score 999)
     lively (score 998)
     spirited (score 997)
  -> call make_quiz({'correct_meaning': 'Able to recover quickly from difficult conditions or setbacks.', 'word': 'resilient', 'wrong_meanings': ['Having a tendency to avoid responsibility or work.', 'Showing a lack of interest or concern about important matters.']})
  <- What does 'resilient' mean?
     A. Showing a lack of interest or concern about important matters.
     B. Able to recover quickly from difficult conditions or setbacks.
     C. Having a tendency to avoid responsibility or work.
     Choose one letter.
ANSWER: To be **resilient** in the context of a person means they have the capacity to bounce back from adversity. It describes someone who, despite facing setbacks, failures, or trauma, is able to recover their strength, spirit, or normal functioning relatively quickly.

### Synonym Candidates
When looking for synonyms for a resilient person, we have to be careful, as many words related to "resilience" actually refer to physical objects (like rubber bands).

1.  **Spirited:** This is a strong candidate. It implies a person has a lively, determined, and courageous nature. A spirited person often possesses the inner fire needed to keep going after a setback.
2.  **Lively:** While this word is related to energy, it is a poor fit for this specific context. "Lively" usually describes someone who is cheerful or active in a social setting, not necessarily someone who is enduring or overcoming hardship.
3.  **Bouncy:** This is a literal synonym for physical elasticity. It does not fit a person recovering from setbacks; calling a person "bouncy" in this context would sound confusing or even dismissive of their struggle.

***

### Quiz
What does 'resilient' mean?

A. Showing a lack of interest or concern about important matters.
B. Able to recover quickly from difficult conditions or setbacks.
C. Having a tendency to avoid responsibility or work.

Choose one letter.

======================================================================
Q3: Look up the dictionary definition of qzxvplmzzk and quiz me on it.
  -> call get_meanings({'word': 'qzxvplmzzk'})
  <- Error: Dictionary lookup failed. No dictionary entry for 'qzxvplmzzk'. Check the spelling.
ANSWER: It appears that "qzxvplmzzk" is not a recognized word in the dictionary. Could you please check the spelling and try again?
````

### Manual check

- **URL checked:** `https://api.datamuse.com/words?rel_syn=resilient&max=5`
- **Date:** 2026-12-18
- **First word:** `bouncy`
- **API raw score:** `1001`
- **Q1 answer score:** `1001`
- **Match:** Yes, the word (`bouncy`) and raw score (`1001`) in the Q1 answer match the live Datamuse API response exactly.

## Part F — Reflections

### 1. Which tools ran and in what order?

In Q2, the agent called `get_meanings`, then `get_synonyms`, and finally `make_quiz` in that exact order. `make_quiz` depended on the earlier `get_meanings` lookup so the quiz's correct option would be grounded in a verified dictionary sense rather than guessed. One mild surprise was that the model paraphrased the dictionary definition into `"Able to recover quickly from difficult conditions or setbacks."` instead of passing the exact string from `get_meanings`, and it skipped `elastic` and `live` to discuss `spirited`, `lively`, and `bouncy`.

### 2. Why use Python for the quiz?

Using plain Python in `make_quiz` guarantees deterministic validation and formatting that an LLM can easily get wrong: it checks that the word is non-empty, enforces 3 to 4 non-empty options, rejects case-insensitive duplicates, shuffles choices with `random.shuffle`, and formats them consistently as `A.`–`D.` without revealing the answer. Judgment still belongs to the model, which must pick the right sense for the student's context and write plausible, clearly wrong distractors. Another vocabulary task suited to a plain Python tool is `score_answer(user_choice, correct_letter)` to grade the learner's response and track mastery across turns.

### 3. What happened when the word was missing?

In Q3, the agent called `get_meanings({'word': 'qzxvplmzzk'})`, received `"Error: Dictionary lookup failed. No dictionary entry for 'qzxvplmzzk'. Check the spelling."`, stopped without calling `make_quiz`, and asked the user to check the spelling. In `my_agent.py`, `fetch_meanings` handles the HTTP 404 on lines 26–31 by catching `requests.HTTPError` when `response.status_code == 404` and raising `ValueError`. Then `get_meanings` catches `(requests.RequestException, ValueError, KeyError, TypeError, AttributeError)` on lines 66–69 and returns a string starting with `"Error:"` instead of crashing the agent.

### 4. How could a successful lookup still mislead a student?

Even when both APIs succeed, Datamuse returns synonyms ranked without sense disambiguation—for example, `bouncy` (score 1001) and `elastic` (score 1000) fit a rubber ball ("returning quickly to original shape") rather than a person recovering from setbacks. If the agent blindly recommended `bouncy` as a synonym for emotional resilience, a student could misuse it in formal writing or sound dismissive. One concrete way to reduce this is to pass the Datamuse candidates back through `get_meanings` (or a context-filtering step in the prompt) to verify that each candidate shares the intended human/psychological sense before presenting it.
