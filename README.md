# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution
### 1. Self-Improving Loop

```mermaid
graph TD
    A[Initial Instructions] --> B[Answer Learn Questions]
    B --> C[Compare Answers and Find Mistakes]
    C --> D[Select Mistakes by Question Type]
    D --> E[Optimizer Improves Instructions]
    E --> F[Test on Check Dataset]
    F --> G{Score improves by 2 points}
    G -->|Yes| H[Keep New Instructions]
    G -->|No| I[Keep Previous Instructions]
    H --> J{Stop Condition Reached}
    I --> J
    J -->|No| B
    J -->|Yes| K[Run Final Test]

```

I used the Analyst LLM to answer questions from the Learn dataset and compared its answers with the correct answers. I selected up to two mistakes from each question type and sent them to the Optimizer LLM. The optimizer was asked to find general calculation rules instead of memorising specific answers. A new version was kept only when its Check score improved by at least 2 percentage points. The loop stopped when there were no more mistakes, when two rounds failed to improve, or when the maximum of five rounds was reached. The Analyst reads the report and question, then returns a numerical answer in JSON format.

### 2. Results

The Check score improved over three rounds. The final version also achieved 100% on the Test dataset.

| Stage | Check Score |
|---|---:|
| Initial | 56% |
| Round 1 | 74% |
| Round 2 | 98% |
| Round 3 | 100% |
| Final Test | **100% (100/100)** |

```mermaid
xychart-beta
    title "Check Scores and Final Test Score"
    x-axis ["Initial", "Round 1", "Round 2", "Round 3", "Test"]
    y-axis "Score (%)" 0 --> 100
    bar [56, 74, 98, 100, 100]
```

The final run used 723 API calls and took about 4.3 minutes. It stopped after Round 4 because no mistakes were found in the Learn dataset.

### 3. Learned Instructions

The optimizer identified several calculation rules from the public desk:

- **Change:** Use percentage change based on the earlier period.
- **Growth:** Use CAGR for periods longer than one year.
- **Share:** Calculate each period's share first, then compare them using percentage points.
- **By how much:** Calculate the amount of change. For an increase or decrease amount, report the positive magnitude.
- **Average and Ratio:** Use the relevant values and periods in the calculation.

One rule may not work for every research desk: the positive magnitude rule for increase and decrease questions depends on the desk's preferred answer style. The agent should learn this from examples rather than assume it is universal.

### 4. Remaining Mistakes

The final Test result was 100/100, so no incorrect answers remained in the final run.

In an earlier trial, the Analyst returned a negative value for a question asking how much net income decreased. The correct answer required a positive amount. This issue was addressed in the final instructions by distinguishing signed changes from the magnitude of an increase or decrease.
