"""BrowseComp-Plus qrel partition helpers.

The public qrels contain three doc types:

* ``gold``: answer docs (a subset of the evidence doc set in the current
  qrel export);
* ``evidence``: bridge docs, which also contain the gold docids;
* negatives: every corpus doc outside the evidence set.

The partition selects which documents go into each role context as full
texts: evidence-only document texts (evidence minus gold, the bridges with
no answer) into the orchestrator prompt, gold document texts plus as many
whole negative document texts as fit into the context window into the
subagent prompt. No tool loop, no search corpus, no read restrictions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def load_qrels(qrel_dir: str | Path) -> dict[str, dict[str, set[str]]]:
    """Return {"gold": {root_uid: {docid,...}}, "evidence": {...}}."""
    qrel_dir = Path(qrel_dir)
    out: dict[str, dict[str, set[str]]] = {"gold": {}, "evidence": {}}
    for name in ("qrel_golds.txt", "qrel_evidence.txt"):
        kind = "gold" if name.startswith("qrel_gold") else "evidence"
        target = out[kind]
        path = qrel_dir / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            uid, docid = parts[0], parts[2]
            target.setdefault(uid, set()).add(docid)
    return out


def load_partition(qrel_dir: str | Path) -> dict[str, dict[str, set[str]]]:
    """Load qrels and return a root_uid -> {"gold": set, "evidence": set} map."""
    raw = load_qrels(qrel_dir)
    out: dict[str, dict[str, set[str]]] = {}
    for uid in set(raw["gold"]) | set(raw["evidence"]):
        out[uid] = {
            "gold": raw["gold"].get(uid, set()),
            "evidence": raw["evidence"].get(uid, set()),
        }
    return out

def start_documents(
    partition: dict[str, dict[str, set[str]]] | None,
    corpus: Any,
    root_uid: str,
    role: str,
) -> list[tuple[str, str]]:
    """Return (docid, full text) start documents for a role.

    Texts are the complete stored document texts (no character truncation):
    evidence-only (bridges, no answer) for the orchestrator, gold for the subagent.
    """
    if not partition or corpus is None:
        return []
    ids = start_docids(partition, root_uid, role)
    texts_by_id = {docid: text for docid, text in corpus.texts_by_docids(ids)}
    return [(docid, texts_by_id.get(docid, "")) for docid in ids]


def negative_docids(
    partition: dict[str, dict[str, set[str]]] | None,
    corpus: Any,
) -> list[str]:
    """Return docids of all corpus docs outside the evidence set.

    Global pool ordered by docid (deterministic fill order); texts are
    fetched lazily by the caller only while the context budget is filled.
    """
    if not partition or corpus is None:
        return []
    evidence: set[str] = set()
    for entry in partition.values():
        evidence.update(entry.get("evidence", set()))
    return [docid for docid in corpus.docids() if docid not in evidence]


def start_docids(
    partition: dict[str, dict[str, set[str]]] | None,
    root_uid: str,
    role: str,
) -> list[str]:
    """Return the start docids for a role.

    ``orchestrator`` sees evidence-only docids (evidence minus gold):
    the bridge hints that contain no answer. ``subagent`` sees gold docids.
    """
    if not partition:
        return []
    entry = partition.get(root_uid) or {}
    if role == "orchestrator":
        docs = (entry.get("evidence", set()) or set()) - (entry.get("gold", set()) or set())
    elif role == "subagent":
        docs = entry.get("gold", set()) or set()
    else:
        return []
    return sorted(docs)


