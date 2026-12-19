# Vocabulary Tutor | Scenario 5

Open this folder in Antigravity. Use Python 3.12 on Windows. The pinned packages
require Python 3.11 or newer. Run these commands in the PowerShell terminal.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Select .venv\Scripts\python.exe as the editor interpreter. No activation is needed.
The tests run offline. A scripted model exercises the real LangChain agent loop
but cannot predict which tools Gemini will select.

## Live run

Get a key from [Google AI Studio](https://aistudio.google.com/apikey).
Paste it after GOOGLE_API_KEY= in .env and save. Leave .env.example blank.
The two vocabulary endpoints need no credentials. If your account lacks the
default model, set GEMINI_MODEL to a tool-capable model available to you.

```powershell
.\.venv\Scripts\python.exe run_live.py
```

The first successful run fills the transcript marker in report.md. Later runs
refresh live_output.txt only. Copy the latest transcript manually if you rerun.
Check that Q1 lists real scores, Q2 uses the dictionary before the quiz, and Q3
reports a missing word. A timeout or provider error is different from a missing
word. Repeat after resolving connectivity or quota issues.

## Understand the code

1. fetch_meanings checks the HTTP status before parsing nested definitions.
   An unknown word may return an error object instead of a list.
2. fetch_synonyms keeps the ranked words and scores. A high score alone does
   not establish that the word fits a particular sentence.
3. The @tool wrappers turn failures into text Gemini can respond to.
   make_quiz shuffles choices locally. It checks duplicates but cannot tell
   whether two differently phrased choices have the same meaning.
4. build_agent accepts a model. ask reads ToolMessage names in execution
   order and extracts text from the final model reply. Each question starts fresh.
5. In test_quiz_by_hand the test substitutes reversal for randomness. This
   makes the correct choice C and allows an exact comparison.

## Before submitting

This is a study project. The assignment requires your own code and writing.
Review and implement the solution yourself and complete the report from your run.
The included pytest_output.txt covers all eight LMS structure tests and 11 additional
test cases. Keep test_structure.py and fake_llm.py unchanged. The original trip
example is in worked_example and is tested separately. After edits, run all
assignment tests again and save their actual output.

```powershell
.\.venv\Scripts\python.exe -m pytest -q | Tee-Object -Variable results
$results | Set-Content -Encoding utf8 pytest_output.txt
```

Check that the eight structure tests were included. Finish the manual score check
and four reflections. Replace RollNo with your actual roll number and run this
only after reviewing the four files for secrets and unfinished sections.

```powershell
Compress-Archive -Path my_agent.py,test_my_agent.py,report.md,pytest_output.txt -DestinationPath RollNo_AmeerHamza_Agent.zip -Force
```

Never submit the project folder, .env, or the virtual environment.
