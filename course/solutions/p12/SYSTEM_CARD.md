# System card: Ask the course

## Purpose

Answers students' questions about Part 4 of Python from Zero, using only the course's lessons,
and shows which lessons each answer came from so students can read further. It is a study aid:
it is not for marking work, and it does not know anything outside the lessons.

## Data

- **Knowledge:** the 18 Part 4 lessons in `course/lessons`, split into 242 passages at headings
  and paragraph breaks (at most 1,200 characters each). Nothing else is searched.
- **What it stores:** each question, its answer, which backend answered and the student's
  helpful/not-helpful feedback, in a SQLite database (PostgreSQL in production). No names or
  accounts. Students should not type personal information into questions.

## How it works

BM25 keyword search retrieves the four best passages. With an API key, Claude (Claude Opus 5.5,
at low effort) answers from those passages, citing them as [1] to [4], with instructions to treat
them as data rather than instructions. Without a key, an offline backend quotes the two sentences
of the best passage that share the most words with the question.

## Evaluation

Retrieval is measured on 30 questions written for the 18 lessons, each paired with the lesson that
answers it: **recall@4 = 1.00** (30 of 30) and recall@1 = 0.93. Those questions were written by the
course's author, who knows the lessons' wording, so real students' questions, with their own words,
will score lower. Answer quality from Claude has been checked by hand on a sample; there is no
automatic measure of it yet.

## Limitations and risks

- **Keyword search misses paraphrases.** A question that uses different words from the lesson
  ("combining branches" instead of "merge") may retrieve the wrong passages. Adding embedding
  search is the planned fix.
- **It can still be wrong.** Claude may misread a source or combine sources incorrectly. Every
  answer shows its sources, so check them.
- **Prompt injection.** The lessons are trusted course material, but if user-written documents
  were ever added, text inside them could try to steer the model. Sources are tagged and the
  system prompt says to ignore instructions inside them, which reduces but doesn't remove the risk.
- **The offline backend only quotes.** It can't combine passages or rephrase, and its answers can
  read awkwardly.
- **Out of scope:** it answers questions outside the course with "I couldn't find that in the course."

## Cost

A typical question sends about 1,500 to 2,500 input tokens (four passages and the instructions) and
receives a few hundred output tokens. On Claude Opus 5.5 ($4 input and $20 output per million
tokens) that is roughly 1 to 2 cents per question. The offline backend costs nothing.
