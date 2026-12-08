"""Registro permanente das investigações (SQLite) e log de eventos (JSONL)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS investigations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem TEXT, backend TEXT, model TEXT, seed INTEGER,
    started_at TEXT, finished_at TEXT, status TEXT, conclusion TEXT, run_dir TEXT
);
CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    investigation_id INTEGER REFERENCES investigations(id),
    iteration INTEGER, expression TEXT, origin TEXT, rationale TEXT,
    dims_ok INTEGER, dims_msg TEXT, params_json TEXT, metrics_json TEXT,
    verdict TEXT, reasons_json TEXT, critique TEXT, bic REAL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    investigation_id INTEGER REFERENCES investigations(id),
    hypothesis_id INTEGER, kind TEXT, inputs_json TEXT, measured REAL
);
"""


def _now():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path, run_dir: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.run_dir = run_dir
        self.log_path = run_dir / "log.jsonl"
        self.inv_id = None

    def event(self, event_name: str, **data):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": _now(), "event": event_name, **data}, ensure_ascii=False, default=str) + "\n")

    def start(self, problem: str, backend: str, model: str, seed: int) -> int:
        cur = self.conn.execute(
            "INSERT INTO investigations(problem, backend, model, seed, started_at, status, run_dir) VALUES (?,?,?,?,?,?,?)",
            (problem, backend, model, seed, _now(), "em andamento", str(self.run_dir)))
        self.conn.commit()
        self.inv_id = cur.lastrowid
        self.event("start", investigation_id=self.inv_id, problem=problem, backend=backend, model=model, seed=seed)
        return self.inv_id

    def experiments(self, kind: str, points: list[dict], y, hypothesis_id: int | None = None):
        self.conn.executemany(
            "INSERT INTO experiments(investigation_id, hypothesis_id, kind, inputs_json, measured) VALUES (?,?,?,?,?)",
            [(self.inv_id, hypothesis_id, kind, json.dumps(p), float(v)) for p, v in zip(points, y)])
        self.conn.commit()
        self.event("experiments", kind=kind, n=len(points), hypothesis_id=hypothesis_id)

    def hypothesis(self, att) -> int:
        h = att.hypothesis
        cur = self.conn.execute(
            "INSERT INTO hypotheses(investigation_id, iteration, expression, origin, rationale, dims_ok, dims_msg,"
            " params_json, metrics_json, verdict, reasons_json, critique, bic) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.inv_id, att.iteration, h.expression, h.origin, h.rationale, int(att.dims_ok), att.dims_msg,
             json.dumps(att.fit.params if att.fit else {}), json.dumps(att.metrics), att.verdict,
             json.dumps(att.reasons, ensure_ascii=False), att.critique, att.bic))
        self.conn.commit()
        self.event("hypothesis", iteration=att.iteration, expression=h.expression, origin=h.origin,
                   verdict=att.verdict, reasons=att.reasons, metrics=att.metrics,
                   params=att.fit.params if att.fit else {})
        return cur.lastrowid

    def finish(self, status: str, conclusion: str):
        self.conn.execute("UPDATE investigations SET finished_at=?, status=?, conclusion=? WHERE id=?",
                          (_now(), status, conclusion, self.inv_id))
        self.conn.commit()
        self.event("finish", status=status, conclusion=conclusion)
