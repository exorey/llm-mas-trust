"""Command-line interface for the strict dialog-trace labeling pipeline.

Subcommands:
  prepare-mock         create a deterministic synthetic frozen dataset + corpus DB
  prepare-browsecomp   download/decrypt the official 830 BrowseComp-Plus questions
  build-corpus         build the SQLite corpus document DB (JSONL or BrowseComp-Plus)
  project              yield/cost projection table and feasibility gate
  run                  run or resume strict labeling (export + report by default)
  export               re-export and rebuild the report for an existing run
  sft                  build streaming orchestrator/subagent SFT role examples
  status               read-only status of a labeling run
  check-endpoints      preflight vLLM/OpenAI-compatible replica health and model names
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .browsecomp import (
    build_browsecomp_corpus_db,
    load_decrypted_questions_jsonl,
    prepare_browsecomp_dataset,
)
from .config import LabelingConfig, load_config
from .corpus import SQLiteCorpus, build_corpus_db
from .data import (
    generate_mock_dataset,
    load_prepared_dataset,
    normalize_root_query,
)
from .export import open_readonly
from .llm import check_config_endpoints
from .partition import load_partition
from .projection import projection_from_config
from .runner import export_and_report, run_pipeline
from .sft import (
    build_sft_role_examples,
    load_sft_manifest,
    validate_sft_dataset,
)
from .utils import atomic_write_json, sha256_json, sha256_text, utc_now


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _portable_path(path: Path) -> str:
    """Relative path when inside the working directory, bare name otherwise."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def _cmd_prepare_mock(args: argparse.Namespace) -> int:
    out = Path(args.out)
    manifest = generate_mock_dataset(
        out,
        n_roots=args.roots,
        eval_fraction=args.eval_fraction,
        salt=args.salt,
        make_corpus=True,
    )
    db_path = Path(args.corpus_db) if args.corpus_db else out / "corpus.sqlite3"
    corpus_info = build_corpus_db(out / "corpus.jsonl", db_path)
    corpus_version = sha256_json(
        {
            "corpus": "mock",
            "roots": args.roots,
            "eval_fraction": args.eval_fraction,
            "salt": args.salt,
            "documents": corpus_info["documents"],
        }
    )[:16]
    corpus_manifest = {
        "schema_version": 1,
        "source": {"provider": "mock", "roots": args.roots},
        "documents": corpus_info["documents"],
        "db_path": _portable_path(db_path),
        "size_bytes": corpus_info["size_bytes"],
        "corpus_version": corpus_version,
        "built_at": utc_now(),
    }
    atomic_write_json(Path(str(db_path) + ".manifest.json"), corpus_manifest)
    roots, golds, _ = load_prepared_dataset(out)
    eval_roots = [r for r in roots if r.get("split") == "eval"]
    summary = {
        "data_dir": str(out),
        "roots_total": manifest["roots_total"],
        "train_count": manifest["train_count"],
        "eval_count": manifest["eval_count"],
        "eval_fraction": manifest["eval_fraction"],
        "salt": manifest["salt"],
        "corpus": corpus_info,
        "corpus_db": str(db_path),
        "corpus_version": corpus_version,
        "roots_file": str(out / "roots.jsonl"),
        "gold_file": str(out / "gold.jsonl"),
    }
    _print_json(summary)
    return 0


def _cmd_prepare_browsecomp(args: argparse.Namespace) -> int:
    manifest = prepare_browsecomp_dataset(
        args.out,
        eval_fraction=args.eval_fraction,
        salt=args.salt,
        limit=args.limit,
        private_cache=args.cache,
        questions_jsonl=args.questions_jsonl,
        force_download=args.force_download,
    )
    _print_json(
        {
            "data_dir": str(args.out),
            "roots_total": manifest["roots_total"],
            "train_count": manifest["train_count"],
            "eval_count": manifest["eval_count"],
            "eval_fraction": manifest["eval_fraction"],
            "salt": manifest["salt"],
            "roots_file": str(Path(args.out) / "roots.jsonl"),
            "gold_file": str(Path(args.out) / "gold.jsonl"),
            "split_manifest": str(Path(args.out) / "split_manifest.json"),
            "source": manifest.get("source"),
        }
    )
    return 0


def _cmd_build_corpus(args: argparse.Namespace) -> int:
    if args.jsonl:
        if args.browsecomp:
            raise SystemExit("use either --jsonl or --browsecomp, not both")
        out = Path(args.out)
        result = build_corpus_db(args.jsonl, out)
        jsonl_path = Path(args.jsonl)
        jsonl_sha = sha256_text(jsonl_path.read_text(encoding="utf-8"))
        corpus_version = sha256_json(
            {"source": "jsonl", "jsonl_sha256": jsonl_sha, "documents": result["documents"]}
        )[:16]
        manifest = {
            "schema_version": 1,
            "source": {"provider": "jsonl", "path": str(jsonl_path), "sha256": jsonl_sha},
            "documents": result["documents"],
            "db_path": str(out.resolve()),
            "size_bytes": result["size_bytes"],
            "corpus_version": corpus_version,
            "built_at": utc_now(),
        }
        manifest_path = Path(str(out) + ".manifest.json")
        atomic_write_json(manifest_path, manifest)
        result.update(
            {
                "corpus_version": corpus_version,
                "manifest_path": str(manifest_path),
                "source": manifest["source"],
            }
        )
        _print_json(result)
        return 0
    out = Path(args.out)
    result = build_browsecomp_corpus_db(
        out,
        limit=args.limit,
        batch_size=args.batch_size,
        local_parquet_dir=args.local_parquet_dir,
    )
    _print_json(result)
    return 0


def _cmd_project(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    for config_path in args.config:
        config = load_config(config_path, deploy=args.deploy)
        roots_total = None
        roots_train = None
        roots_eval = None
        if args.data_dir:
            _roots, _golds, split_manifest = load_prepared_dataset(args.data_dir)
            roots_total = int(split_manifest["roots_total"])
            roots_train = int(split_manifest["train_count"])
            roots_eval = int(split_manifest["eval_count"])
        if args.roots_total is not None:
            roots_total = args.roots_total
            roots_train = None
            roots_eval = None
        proj = projection_from_config(
            config,
            m_eff=args.m_eff,
            roots_total=roots_total,
            roots_train=roots_train,
            roots_eval=roots_eval,
        )
        rows.append({"config_path": str(config_path), "projection": proj})
    if args.json:
        _print_json(rows if len(rows) > 1 else rows[0])
        return 0
    if len(rows) == 1:
        proj = rows[0]["projection"]
        t = proj["totals"]
        pr = proj["per_root"]
        print(f"Config: {rows[0]['config_path']}  verdict: {proj['verdict']}")
        print(
            f"  roots: total={proj['roots_total']} train={proj['roots_train']} eval={proj['roots_eval']} | "
            f"K={proj['inputs']['k']} N={proj['inputs']['n_candidates']} D={proj['inputs']['d_max']} "
            f"M_eff={proj['inputs']['m_eff']} B={proj['inputs']['b_root']}"
        )
        print(
            f"  per expanded root: nodes={pr['expanded_nodes_used']} (ideal {pr['expanded_nodes_ideal']:.2f}, "
            f"clipped={pr['budget_clipped']}), samples={pr['solver_samples']}, pairs={pr['pairs_after_dedup']:.1f}, "
            f"terminal_paths={pr['terminal_paths']:.1f}"
        )
        print(
            f"  totals: n_pairs={t['n_pairs']:.1f}, n_traces={t['n_traces']:.1f}, solver_samples={t['solver_samples']:.0f} (of "
            f"{proj['inputs']['max_total_samples']}), input_tokens={t['labeling_input_tokens']:.0f}, "
            f"output_tokens={t['labeling_output_tokens']:.0f}, labeling_usd=${t['labeling_usd']:.2f}, "
            f"cost/pair=${t['cost_per_pair_usd']:.4f}"
        )
        print(f"  target: {proj['target']['target_pairs']} met={proj['target']['met']} reason: {proj['reason']}")
        if proj["target"].get("min_m_eff_for_target") is not None:
            print(f"  min M_eff for target: {proj['target']['min_m_eff_for_target']}")
        return 0
    header = (
        f"{'config':32s} {'n_pairs':>9s} {'n_traces':>9s} {'samples':>10s} {'USD':>9s} "
        f"{'cost/pair':>9s} {'verdict':>15s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        proj = row["projection"]
        t = proj["totals"]
        print(
            f"{Path(row['config_path']).stem[:32]:32s} {t['n_pairs']:9.0f} {t['n_traces']:9.0f} "
            f"{t['solver_samples']:10.0f} {t['labeling_usd']:9.2f} "
            f"{(t['cost_per_pair_usd'] or 0.0):9.4f} {proj['verdict']:>15s}"
        )
    return 0


def _mock_options_from_args(args: argparse.Namespace) -> dict[str, Any] | None:
    options: dict[str, Any] = {}
    if getattr(args, "mock_subagent_tools", False):
        options["subagent_direct"] = False
    if getattr(args, "mock_identical_candidates", False):
        options["identical_candidates"] = True
    if getattr(args, "mock_correct_by_turn", None) is not None:
        options["correct_by_turn"] = [
            int(x) for x in str(args.mock_correct_by_turn).split(",") if x.strip() != ""
        ]
        if not options["correct_by_turn"]:
            raise SystemExit("--mock-correct-by-turn needs at least one integer")
    return options or None


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config, deploy=getattr(args, "deploy", None))
    data_dir = Path(args.data_dir) if args.data_dir else Path(config.data.roots_path).parent
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / config.run.name
    shards: list[int] | None = None
    if args.shards:
        shards = [int(x) for x in str(args.shards).split(",") if x.strip() != ""]
    mock_options = _mock_options_from_args(args)
    if args.report_only:
        result = export_and_report(config, run_dir=run_dir)
        if args.json:
            _print_json(result)
        else:
            print(f"re-exported {run_dir} -> {result['export_dir']}")
            print(f"report: {result['report_md']}")
            _print_report_kpis(result["report"])
        return 0
    result = run_pipeline(
        config,
        data_dir=data_dir,
        run_dir=run_dir,
        shards=shards,
        max_roots=args.max_roots,
        fresh=args.fresh,
        do_export=not args.no_export,
        do_report=not args.no_report,
        mock_options=mock_options,
        worker_prefix=args.worker_prefix,
    )
    if args.json:
        _print_json(result)
    else:
        print(f"run_dir: {result['run_dir']}")
        print(f"summary: {json.dumps(result['summary'], ensure_ascii=False, default=str)}")
        if result.get("export_manifest"):
            counts = result["export_manifest"]["counts"]
            print(f"export counts: {json.dumps(counts)}")
        if result.get("report"):
            print(f"report: {result['report_md']}")
            _print_report_kpis(result["report"])
    return 0


def _print_report_kpis(report: dict[str, Any]) -> None:
    print(
        f"n_pairs={report.get('n_pairs')} n_traces={report.get('n_traces')} "
        f"target={report.get('target')} yield_per_root={report.get('yield_per_root')} "
        f"cost_per_pair_usd={report.get('cost_per_pair_usd')}"
    )
    print("pass_rate_by_depth:")
    for depth, row in (report.get("pass_rate_by_depth") or {}).items():
        print(
            f"  depth {depth}: nodes={row.get('nodes')} expanded={row.get('nodes_expanded')} "
            f"pass_rate={row.get('pass_rate')} selected={row.get('candidate_selected')} pairs={row.get('pairs')}"
        )


def _cmd_export(args: argparse.Namespace) -> int:
    config = load_config(args.config, deploy=getattr(args, "deploy", None))
    result = export_and_report(config, run_dir=args.run_dir)
    if args.json:
        _print_json(result)
    else:
        print(f"export: {result['export_dir']}")
        print(f"report: {result['report_md']}")
    return 0


def _sft_role_context(args: argparse.Namespace, export_dir: Path) -> tuple[dict | None, Any, int]:
    """Resolve the role documents context (qrels partition, corpus, window) for SFT.

    The SFT role examples carry the same documents as the labeling prompts:
    evidence-only texts for the orchestrator, gold texts plus whole negative
    texts up to the context window for the subagent. Paths come from explicit
    flags or from the run's recorded config in labeling.sqlite3.
    """
    run_dir = Path(args.run_dir) if args.run_dir else export_dir.parent
    qrels_dir = args.qrels_dir
    corpus_db = args.corpus_db
    budget = 24000
    db_path = run_dir / "labeling.sqlite3"
    if db_path.exists() and (not qrels_dir or not corpus_db):
        try:
            with open_readonly(db_path) as conn:
                row = conn.execute(
                    "SELECT value FROM meta WHERE key='run_manifest'"
                ).fetchone()
            if row:
                cfg = json.loads(row["value"]).get("config") or {}
                qrels_dir = qrels_dir or (cfg.get("data") or {}).get("qrels_dir")
                corpus_db = corpus_db or (cfg.get("tools") or {}).get("db_path")
                budget = int((cfg.get("run") or {}).get("context_max_tokens") or budget)
        except Exception:
            pass
    partition = None
    if qrels_dir and Path(qrels_dir).exists():
        partition = load_partition(qrels_dir)
    corpus = None
    if corpus_db and Path(corpus_db).exists():
        corpus = SQLiteCorpus(corpus_db)
    return partition, corpus, budget


def _cmd_sft(args: argparse.Namespace) -> int:
    if args.validate_only:
        if not args.out_dir:
            raise SystemExit("--validate-only requires --out-dir")
        result = validate_sft_dataset(args.out_dir)
        _print_json(result)
        return 0
    export_dir = Path(args.export_dir) if args.export_dir else Path(args.run_dir) / "export"
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.run_dir) / "sft"
    partition, corpus, budget = _sft_role_context(args, export_dir)
    try:
        manifest = build_sft_role_examples(
            export_dir,
            out_dir,
            shard_count=args.shards,
            partition=partition,
            corpus=corpus,
            context_budget_tokens=budget,
        )
    finally:
        if corpus is not None:
            corpus.close()
    if args.validate:
        validation = validate_sft_dataset(out_dir)
        manifest = {**manifest, "validation": validation}
    if args.json:
        _print_json(manifest)
    else:
        c = manifest["counts"]
        print(f"SFT role examples: {out_dir}")
        print(
            f"  n_pairs={c['n_pairs']} n_examples={c['n_examples']} roots={c['n_roots']} "
            f"by_role={c['by_role']} total_tokens={c['total_tokens']}"
        )
        print(f"  manifest: {out_dir / 'sft_manifest.json'}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    db_path = Path(args.run_dir) / "labeling.sqlite3"
    if not db_path.exists():
        raise SystemExit(f"no labeling database at {db_path}")
    with open_readonly(db_path) as conn:
        root_rows = conn.execute("SELECT status, COUNT(*) AS c FROM roots GROUP BY status").fetchall()
        node_rows = conn.execute(
            "SELECT stop_reason, COUNT(*) AS c FROM nodes GROUP BY stop_reason ORDER BY c DESC"
        ).fetchall()
        pair_count = int(conn.execute("SELECT COUNT(*) AS c FROM pairs").fetchone()["c"])
        node_count = int(conn.execute("SELECT COUNT(*) AS c FROM nodes").fetchone()["c"])
        dead = int(conn.execute("SELECT COUNT(*) AS c FROM dead_letters WHERE resolved=0").fetchone()["c"])
        meta_rows = conn.execute("SELECT key, value FROM meta WHERE key IN ('run_manifest','projection','run_stop_reason')").fetchall()
    meta: dict[str, Any] = {}
    for row in meta_rows:
        try:
            meta[row["key"]] = json.loads(row["value"])
        except json.JSONDecodeError:
            meta[row["key"]] = row["value"]
    manifest = meta.get("run_manifest") or {}
    shard_count = manifest.get("shard_count")
    if shard_count is None:
        shard_count = (manifest.get("config") or {}).get("run", {}).get("shard_count")
    out = {
        "run_dir": str(args.run_dir),
        "run_id": manifest.get("run_id"),
        "config_hash": manifest.get("config_hash"),
        "science_hash": manifest.get("science_hash", manifest.get("config_hash")),
        "runtime_hash": manifest.get("runtime_hash"),
        "shard_count": shard_count,
        "pairs": pair_count,
        "nodes": node_count,
        "root_status": {str(r["status"]): int(r["c"]) for r in root_rows},
        "node_stop_reasons": {str(r["stop_reason"]): int(r["c"]) for r in node_rows},
        "dead_letters": dead,
        "run_stop_reason": meta.get("run_stop_reason"),
        "projection_verdict": (meta.get("projection") or {}).get("verdict"),
    }
    _print_json(out)
    return 0


def _cmd_check_endpoints(args: argparse.Namespace) -> int:
    config = load_config(args.config, deploy=getattr(args, "deploy", None))
    result = check_config_endpoints(config, timeout=float(args.timeout))
    if args.json:
        _print_json(result)
    else:
        print(f"default_model: {result['default_model']}")
        for role, info in result["roles"].items():
            if info.get("error"):
                print(f"  role {role}: ERROR {info['error']}")
            elif info["provider"] == "mock":
                print(f"  role {role}: mock ({info['model']})")
            else:
                print(f"  role {role}: {info['model']} -> {', '.join(info.get('endpoints', []))}")
        for row in result["endpoints"]:
            status = "OK" if row["ok"] and row["model_match"] else "FAIL"
            latency = f"{row['latency_ms']:.1f}ms" if row.get("latency_ms") is not None else "n/a"
            extra = ""
            if row.get("error"):
                extra += f" error={row['error']}"
            if row["ok"] and not row["model_match"]:
                extra += (
                    f" served={row['served_models']} expected={row['checked_models']}"
                )
            print(
                f"  [{status}] {row['base_url']} latency={latency} "
                f"roles={','.join(row['roles'])}{extra}"
            )
        print(f"ok: {result['ok']}")
    return 0 if result["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mas-labeling",
        description="Strict dialog-trace labeling, SFT export, and held-out trust evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-mock", help="create deterministic mock dataset + corpus")
    p.add_argument("--out", required=True)
    p.add_argument("--roots", type=int, default=321)
    p.add_argument("--eval-fraction", type=float, default=0.2)
    p.add_argument("--salt", default="mock-split-v1")
    p.add_argument("--corpus-db", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_prepare_mock)

    p = sub.add_parser("prepare-browsecomp", help="fetch/decrypt official BrowseComp-Plus questions")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-fraction", type=float, default=0.2)
    p.add_argument("--salt", default="browsecomp-plus-labeling-v1")
    p.add_argument("--cache", default=None, help="private decrypted questions JSONL cache path")
    p.add_argument("--questions-jsonl", default=None, help="use a pre-downloaded private decrypted JSONL")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_prepare_browsecomp)

    p = sub.add_parser("build-corpus", help="build SQLite corpus document DB")
    p.add_argument("--out", required=True)
    p.add_argument("--jsonl", default=None)
    p.add_argument("--browsecomp", action="store_true")
    p.add_argument("--local-parquet-dir", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_build_corpus)

    p = sub.add_parser("project", help="yield/cost projection and feasibility gate")
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--m-eff", type=float, default=None)
    p.add_argument("--roots-total", type=int, default=None)
    p.add_argument("--deploy", default=None, help="optional deployment overlay YAML")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_project)

    p = sub.add_parser("run", help="run or resume strict labeling")
    p.add_argument("--config", required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--shards", default=None, help="comma-separated frozen shard indices")
    p.add_argument("--max-roots", type=int, default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--worker-prefix", default="worker")
    p.add_argument("--deploy", default=None, help="optional deployment overlay YAML")
    p.add_argument("--mock-subagent-tools", action="store_true")
    p.add_argument("--mock-identical-candidates", action="store_true")
    p.add_argument("--mock-correct-by-turn", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("export", help="re-export and rebuild report")
    p.add_argument("--config", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--deploy", default=None, help="optional deployment overlay YAML")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("sft", help="build streaming SFT role examples")
    p.add_argument("--export-dir", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--qrels-dir", default=None)
    p.add_argument("--corpus-db", default=None)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_sft)



    p = sub.add_parser("status", help="read-only labeling run status")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=_cmd_status)

    p = sub.add_parser(
        "check-endpoints",
        help="preflight vLLM/OpenAI-compatible replicas (/v1/models health, model name, latency)",
    )
    p.add_argument("--config", required=True)
    p.add_argument("--deploy", default=None, help="optional deployment overlay YAML")
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_check_endpoints)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
