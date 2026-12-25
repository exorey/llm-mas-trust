"""scripts/train_sft.py: prefix-stable assistant-only labels and dataset loading."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from support import ROOT


def _load_train_sft():
    path = ROOT / "scripts" / "train_sft.py"
    spec = importlib.util.spec_from_file_location("train_sft_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


train_sft = _load_train_sft()

_TOKEN_RE = re.compile(r"<\|[a-z]+\|>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class FakeChatTokenizer:
    """Deterministic whitespace/marker tokenizer with a prefix-stable template."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.inverse: dict[int, str] = {}

    def _id(self, token: str) -> int:
        if token not in self.vocab:
            self.vocab[token] = len(self.vocab) + 1
            self.inverse[self.vocab[token]] = token
        return self.vocab[token]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts: list[str] = []
        for message in messages:
            parts.append(f"<|{message['role']}|>")
            parts.append(str(message["content"]))
            parts.append("<|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return " ".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False):
        tokens = _TOKEN_RE.findall(text)
        return {"input_ids": [self._id(t) for t in tokens], "tokens": tokens}


class NonPrefixStableTokenizer(FakeChatTokenizer):
    """Adds a different leading marker only when asked for a generation prompt."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        if add_generation_prompt:
            return "<|reserved|> " + text
        return text


MESSAGES = [
    {"role": "system", "content": "you are a precise agent"},
    {"role": "user", "content": "solve task alpha"},
    {"role": "assistant", "content": '{"action": "search", "query": "alpha"}'},
    {"role": "user", "content": "TOOL RESULT (JSON):\n" + json.dumps({"ok": True, "results": []})},
    {"role": "assistant", "content": '{"action": "answer", "answer": "done"}'},
]


def test_prefix_stable_labels_mask_everything_but_assistant_turns():
    tok = FakeChatTokenizer()
    ids, labels = train_sft.build_prefix_stable_labels(tok, MESSAGES)
    assert len(ids) == len(labels)
    assert any(label != -100 for label in labels)
    assert any(label == -100 for label in labels)
    labeled_positions = [i for i, label in enumerate(labels) if label != -100]
    # Every labeled position is assigned its true full-sequence token id.
    assert all(labels[i] == ids[i] for i in labeled_positions)
    labeled_strings = [tok.inverse[label] for label in labels if label != -100]
    # Both assistant targets are supervised.
    joined = " ".join(labeled_strings)
    assert "search" in joined and "alpha" in joined and "answer" in joined and "done" in joined
    # Non-assistant prompt/tool text is never supervised.
    assert "system" not in labeled_strings
    assert "user" not in labeled_strings
    assert "solve" not in labeled_strings
    assert "task" not in labeled_strings
    assert "TOOL" not in labeled_strings
    assert "RESULT" not in labeled_strings
    assert "ok" not in labeled_strings
    # Two assistant turns -> two end markers are included as part of each target.
    assert labeled_strings.count("<|end|>") == 2
    # Exactly the assistant spans are labeled: contiguous blocks ending at <|end|>.
    blocks: list[list[str]] = []
    current: list[str] = []
    for i, label in enumerate(labels):
        if label == -100:
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(tok.inverse[label])
    if current:
        blocks.append(current)
    assert len(blocks) == 2
    assert blocks[0][-1] == "<|end|>" and blocks[1][-1] == "<|end|>"
    assert "{" in blocks[0] and "<|end|>" in blocks[1]
    # Prefix tokens are masked from position 0 up to the first assistant span.
    first_target = labeled_positions[0]
    assert all(label == -100 for label in labels[:first_target])


def test_non_prefix_stable_template_raises_instead_of_corrupting_labels():
    tok = NonPrefixStableTokenizer()
    with pytest.raises(ValueError, match="chat template is not prefix-stable"):
        train_sft.build_prefix_stable_labels(tok, MESSAGES)


def test_assistant_first_and_no_assistant_examples_raise():
    tok = FakeChatTokenizer()
    with pytest.raises(ValueError, match="assistant message cannot be first"):
        train_sft.build_prefix_stable_labels(
            tok, [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]
        )
    with pytest.raises(ValueError, match="example has no assistant target tokens"):
        train_sft.build_prefix_stable_labels(
            tok, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        )


def test_single_assistant_turn_last_is_labeled_entirely(tmp_path):
    tok = FakeChatTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "prompt"},
        {"role": "assistant", "content": '{"question": "what?"}'},
    ]
    ids, labels = train_sft.build_prefix_stable_labels(tok, messages)
    suffix_tokens = [tok.inverse[label] for label in labels if label != -100]
    assert suffix_tokens[0] == "{"
    assert suffix_tokens[-1] == "<|end|>"
    assert "question" in suffix_tokens and "what" in suffix_tokens
    assert "sys" not in suffix_tokens and "prompt" not in suffix_tokens


def test_parse_args_defaults_and_repeatable_data_dir():
    args = train_sft.parse_args(["--data-dir", "a", "--data-dir", "b", "--dry-run"])
    assert args.data_dir == ["a", "b"]
    assert args.dry_run is True
    assert args.method == "qlora"
    assert args.roles == "orchestrator,subagent"
    assert args.max_seq_len == 8192
    assert args.seed == 42
    assert args.lora_r == 64 and args.lora_alpha == 128
    lora = train_sft.parse_args(
        ["--data-dir", "x", "--method", "lora", "--roles", "subagent", "--epochs", "3", "--learning-rate", "1e-4"]
    )
    assert lora.method == "lora" and lora.roles == "subagent"
    assert lora.epochs == 3.0 and lora.learning_rate == 1e-4
    with pytest.raises(SystemExit):
        train_sft.parse_args(["--data-dir", "x", "--method", "bogus"])


def test_resolve_jsonl_files_and_load_rows(tmp_path):
    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    shard_a = sft_dir / "sft_role_examples-00000-of-00002.jsonl"
    shard_b = sft_dir / "sft_role_examples-00001-of-00002.jsonl"
    (sft_dir / "ignored.txt").write_text("x")
    rows = [
        {"role": "orchestrator", "messages": [], "example_id": "e1"},
        {"role": "subagent", "messages": [], "example_id": "e2"},
        {"role": "orchestrator", "messages": [], "example_id": "e3"},
        {"role": "other", "messages": [], "example_id": "e4"},
    ]
    shard_a.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n\n")
    shard_b.write_text("\n".join(json.dumps(r) for r in rows[2:]) + "\n")

    files = train_sft.resolve_jsonl_files([str(sft_dir)])
    assert files == sorted([str(shard_a), str(shard_b)])
    # Explicit file plus directory deduplicates.
    assert train_sft.resolve_jsonl_files([str(sft_dir), str(shard_a), str(shard_a)]) == files
    with pytest.raises(FileNotFoundError, match="SFT input path not found"):
        train_sft.resolve_jsonl_files([str(tmp_path / "missing")])
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no sft_role_examples"):
        train_sft.resolve_jsonl_files([str(empty)])

    all_rows = train_sft.load_rows(files, {"orchestrator", "subagent"}, None)
    assert [r["example_id"] for r in all_rows] == ["e1", "e2", "e3"]
    assert [r["example_id"] for r in train_sft.load_rows(files, {"other"}, None)] == ["e4"]
    filtered = train_sft.load_rows(files, {"orchestrator"}, None)
    assert [r["example_id"] for r in filtered] == ["e1", "e3"]
    limited = train_sft.load_rows(files, {"orchestrator", "subagent"}, 2)
    assert [r["example_id"] for r in limited] == ["e1", "e2"]
    assert train_sft.load_rows(files, {"solver"}, None) == []
    with pytest.raises(FileNotFoundError):
        train_sft.resolve_jsonl_files([])
