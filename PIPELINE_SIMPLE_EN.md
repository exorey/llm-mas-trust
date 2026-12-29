# The mas-labeling pipeline in plain words

In one sentence: we prepare data where the answer is reachable only through a
conversation between two roles whose contexts hold DIFFERENT documents.
Everything else (IG, gates, budget, report) is scaffolding around this single
fact.

---

## 1. What happens at all (no details)

There is a user question. There is a large document corpus (SQLite, 100195
documents in `data/browsecomp/corpus.sqlite3`). For each question (root), the
corpus documents are split into three roles:

- gold: answer documents that contain the concrete answer to the question;
- evidence: bridges, descriptions that lead to the answer but do not contain
  the answer itself;
- negatives: everything else in the corpus (noise), 95155 documents.

The same model (for all roles) plays two roles:

- orchestrator: receives only evidence-minus-gold (bridges without the answer)
  and asks the subagent one question in JSON format;
- subagent: receives gold (answer texts) plus whole negatives up to the context
  window edge and answers once in JSON.

Then the solver tries to answer from the dialogue, the judge checks against
gold, and IG (information gain) decides which pairs to keep. That part is no
longer about "who sees what", it is selection. The core fact of the pipeline is
that knowledge is split by role, and the only path from a "bridge" to the
"answer" is the text of the orchestrator's question.

---

## 2. Who sees what. Concretely, root 1 from qrels

Files `bcplus_qrels/qrel_golds.txt` and `qrel_evidence.txt`, line format
`root_uid Q0 docid 1`. For root 1:

- evidence set: 8 documents, including 33326 and 70959 (these are gold);
- gold set: {33326, 70959} (gold is always a subset of evidence).

What goes into the context:

- orchestrator: evidence MINUS gold, that is bridges that contain no answer.
  For root 1, for example, docids 29239, 45240, 47669, 52715, 90282, 98979
  (gold 33326/70959 are subtracted; numbers come from a real run);
- subagent: gold texts 33326 and 70959 in full, then whole negatives while they
  fit into the window (budget 24000 tokens, reserve 1024).

Verified on 20 roots of the real corpus: gold leakage to the orchestrator 0 out
of 20. No section header ("Start ... documents:") appears in the prompt: blocks
simply follow as `- docid 29239:` lines followed by the full text.

---

## 3. Example of what it looks like in context (illustration, not real texts)

Orchestrator prompt (simplified):

    Public task: <text of the user question>
    Dialogue: <empty or previous turns>
    - docid 29239:
    <entire text of document 29239, in full, untruncated>
    - docid 45240:
    <entire text of document 45240, in full>

The orchestrator writes exactly one JSON:

    {"question": "In what year did the doctor from Ghana who sailed on
     Copacabana finish his studies from the books in document 45240?"}

Subagent prompt:

    Public task: <the same question>
    Dialogue: <the same dialogue>
    Orchestrator question: <the question above>
    - docid 33326:
    <entire answer text of 33326>
    - docid 70959:
    <entire answer text of 70959>
    - docid 91023:
    <whole negative document, noise>
    - docid 58811:
    <another whole negative while the window fits>

The subagent writes exactly one JSON:

    {"answer": "1952"}

There are no anchors, hints, "attempt index", or separate sections about
gold/evidence in the prompt. Only the role's documents, the task and the
dialogue.

---

## 4. Why it cannot be simpler (and why this is not search)

- There is no search at all. Neither the orchestrator nor the subagent calls
  tools. There is no read, no search, no tool_cache, no loop "asked a tool and
  got an observation". The subagent answers directly from what is already in
  its context.
- If the orchestrator got full evidence (including gold), it would see the
  answer itself and the question would become a retelling, not a bridge. Hence
  strictly evidence-minus-gold. This is one line in `partition.start_docids`:
  `docs = evidence - gold`.
- If the subagent got evidence bridges, it would read the answer from them and
  the channel would not be needed. Hence the subagent gets only gold plus
  negatives.
- Negatives are whole, not truncated: a document either fits whole and is
  included, or is skipped. Character truncation was removed on purpose.

The document is the message. There is no other knowledge channel between the
roles: no separate anchor text, no "bridge phrase", no "question groundedness"
metric (all of that was in the previous version and was removed after the
remark "we do not need the other complications").

---

## 5. What happens after the exchange (briefly, step by step)

1. A question root (depth 1). The orchestrator formulates a question, the
   subagent answers: one pair (question, answer); question/answer tokens are
   counted (these are the "communication tokens", a volume account, not a
   dialogue level).
2. N such candidates (different seed/temperature per attempt index; the prompt
   text is the same, no candidate anchors).
3. K solver samples at s_post: the solver sees the public task and the dialogue
   (the pair's question and answer) and writes its final answer.
4. The judge (a separate role; gold is only here, not in the role prompts)
   returns correct/incorrect.
5. Gate (accuracy + p_min + IG): keep pairs where p_post > p_pre (the answer
   after the exchange is less uncertain than before), p_post >= p_min and
   IG >= eps_ig in strict mode. IG is the center of the article, do not touch
   it.
6. Then dedup, budget, tree by depth, SFT pair export, report.

Tree and budgets are about how many pairs we can afford to sample, not about
how knowledge flows between roles. Do not confuse them.

---

## 6. What is measured (and what is honestly not measured)

Measured:
- pair correctness: subagent answer against gold (judge), IG gate, dedup;
- token volume of the one-turn pair exchange (communication tokens) in the
  report;
- how many formulations/pairs passed gates, tree, budget.

Honestly not measured (by design, not a bug):
- "communication level" as behavior: the exchange is always one turn, the
  orchestrator does not answer itself, there is no convergence of two
  perspectives. There is exchange volume and answer correctness, nothing more;
- "did the bridge help": not measured because anchors and the grounded flag
  were removed. The prompt simply carries the role's documents.

If a behavioral level is ever wanted, what must come back is multi-turn
interaction and the orchestrator answering, not anchors in the prompt.

---

## 7. Where the main parts live (map, 5 lines)

- `src/mas_labeling/partition.py` `start_docids`/`start_documents`: who gets
  which docids (role -> documents). The most important line of the project.
- `src/mas_labeling/roles.py` `orchestrator_messages`/`subagent_initial_messages`:
  assembling prompts from the public task, dialogue and document blocks.
- `src/mas_labeling/prompts/orchestrator_v1.md`, `subagent_v1.md`: the prompt
  texts themselves (no section headers, no anchors).
- `src/mas_labeling/engine.py` `_generate_candidate`: one orchestrator turn,
  one subagent answer, subagent context = gold + whole negatives up to the
  window.
- `src/mas_labeling/report.py`: report (communication tokens, gates, tree,
  cost). Gold only in `scorer.py`/`judge.py`.

---

## 8. How to run (briefly)

- Local smoke run (mock corpus): `configs/mock_smoke.yaml`.
- Checks: `PYTHONPATH=src:tests python -m pytest tests -q -p no:cacheprovider`,
  all configs load, `py_compile` of all modules.

---

## 9. One sentence (if very short)

The pipeline has one mechanism: the role determines which documents enter its
context in full (the orchestrator gets bridges without the answer, the subagent
gets answer documents plus noise up to the window), the exchange is one turn
of question and answer, then IG selects pairs, and that is all.

No search. No anchors. No knowledge channel other than the role's documents
and the question text.
