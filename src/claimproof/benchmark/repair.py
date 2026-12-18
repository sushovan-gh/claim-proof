"""Certificate-guided self-correction harness and unguided retry baseline."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp

from claimproof.benchmark.tasks import BenchmarkTask, TaskStep, execute_task_steps
from claimproof.certificate import ClaimProofCertificate
from claimproof.models import HazardFinding, HazardType, Verdict
from claimproof.runtime import ClaimProofSession


@dataclass
class RepairOutcome:
    """Outcome of attempting to repair a candidate pipeline."""

    task_id: str
    method: str
    initial_exact_match: bool
    repaired_exact_match: bool
    initial_verdict: str
    repaired_verdict: str
    rounds_used: int
    initial_value: float | None
    repaired_value: float | None
    ground_truth_value: float


def _values_exact_match(val: float | None, gt: float, rel_tol: float = 1e-4) -> bool:
    if val is None:
        return False
    return abs(val - gt) / max(abs(gt), 1e-9) <= rel_tol


def _append_where(select_node: exp.Select, cond_expr: exp.Expression) -> None:
    existing = select_node.args.get("where")
    if isinstance(existing, exp.Where) and existing.this is not None:
        new_cond = exp.and_(existing.this.copy(), cond_expr)
        select_node.set("where", exp.Where(this=new_cond))
    else:
        select_node.set("where", exp.Where(this=cond_expr))


def _iter_all_selects(root: exp.Expression) -> list[exp.Select]:
    """Return CTE SELECTs first, then the outer SELECT."""
    selects: list[exp.Select] = []
    if isinstance(root, exp.Select):
        with_clause = root.args.get("with_")
        if isinstance(with_clause, exp.With):
            for cte in with_clause.expressions:
                if isinstance(cte.this, exp.Select):
                    selects.append(cte.this)
        selects.append(root)
    return selects


def _repair_sql_for_finding(sql: str, finding: HazardFinding) -> str:
    """Apply a principled, certificate-guided AST rewrite for a single HazardFinding."""
    try:
        parsed = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return sql

    if not isinstance(parsed, exp.Select):
        return sql

    ht = finding.hazard_type
    ev = finding.metrics or {}
    aff_tables = [
        str(ev[k]).lower()
        for k in ("table", "left_table", "right_table", "fine_table", "coarse_table")
        if ev.get(k)
    ]
    aff_cols = []
    if ev.get("column"):
        aff_cols.append(str(ev["column"]).lower())
    for k in ("key_columns", "join_keys", "right_keys", "left_keys"):
        if isinstance(ev.get(k), list):
            aff_cols.extend(str(c).lower() for c in ev[k])

    # ------------------------------------------------------------------
    # 1. SCD2_LEAKAGE: inject <alias>.is_current = TRUE on leaked SCD2 table
    # ------------------------------------------------------------------
    if ht == HazardType.SCD2_LEAKAGE:
        for sel in _iter_all_selects(parsed):
            for j in list(sel.args.get("joins") or []):
                if isinstance(j.this, exp.Table):
                    tname = j.this.name.lower()
                    if tname in aff_tables or "scd2" in tname:
                        alias = j.this.alias or tname
                        if "is_current" not in sel.sql(dialect="duckdb").lower():
                            cond = sqlglot.parse_one(f"{alias}.is_current = TRUE", read="duckdb")
                            _append_where(sel, cond)
        return parsed.sql(dialect="duckdb")

    # ------------------------------------------------------------------
    # 2. JOIN_FANOUT: pre-aggregate / deduplicate fanned-out right-hand table
    # ------------------------------------------------------------------
    if ht == HazardType.JOIN_FANOUT:
        right_tbl = str(ev.get("right_table") or (aff_tables[1] if len(aff_tables) > 1 else "")).lower()
        join_keys = [str(k).lower() for k in (ev.get("right_keys") or ev.get("join_keys") or [])]
        for sel in _iter_all_selects(parsed):
            for j in list(sel.args.get("joins") or []):
                if isinstance(j.this, exp.Table) and j.this.name.lower() == right_tbl:
                    alias = j.this.alias or right_tbl
                    # Infer join key from ON clause if not in evidence
                    if not join_keys and isinstance(j.args.get("on"), exp.Expression):
                        for eq in j.args["on"].find_all(exp.EQ):
                            for side in (eq.this, eq.expression):
                                if isinstance(side, exp.Column) and (side.table or "").lower() == alias.lower():
                                    join_keys.append(side.name.lower())
                    if join_keys:
                        key_list = ", ".join(dict.fromkeys(join_keys))
                        # Preserve any other columns of alias referenced in sel projections via MIN()
                        extra_cols: list[str] = []
                        for col in sel.find_all(exp.Column):
                            if (col.table or "").lower() == alias.lower():
                                cname = col.name.lower()
                                if cname not in join_keys and cname not in extra_cols:
                                    extra_cols.append(cname)
                        agg_parts = [key_list] + [f"MIN({c}) AS {c}" for c in extra_cols]
                        sub_sql = f"(SELECT {', '.join(agg_parts)} FROM {right_tbl} GROUP BY {key_list}) AS {alias}"
                        j.set("this", sqlglot.parse_one(sub_sql, read="duckdb"))
        return parsed.sql(dialect="duckdb")

    # ------------------------------------------------------------------
    # 3. NULL_ATTRITION: NOT IN -> NOT EXISTS, != -> (IS NULL OR !=), INNER -> LEFT
    # ------------------------------------------------------------------
    if ht == HazardType.NULL_ATTRITION:
        msg_lower = finding.message.lower()
        for sel in _iter_all_selects(parsed):
            # 3a. NOT IN subquery
            for not_node in list(sel.find_all(exp.Not)):
                if isinstance(not_node.this, exp.In) and isinstance(not_node.this.args.get("query"), exp.Subquery):
                    in_node = not_node.this
                    outer_col = in_node.this.sql(dialect="duckdb")
                    if "." not in outer_col:
                        outer_from = sel.args.get("from_")
                        if isinstance(outer_from, exp.From) and isinstance(outer_from.this, exp.Table):
                            outer_ref = outer_from.this.alias or outer_from.this.name
                            outer_col = f"{outer_ref}.{outer_col}"
                    sub_sel = in_node.args["query"].this
                    if isinstance(sub_sel, exp.Select) and sub_sel.expressions:
                        sub_col = sub_sel.expressions[0].sql(dialect="duckdb")
                        sub_from = sub_sel.args.get("from_")
                        if sub_from is not None:
                            sub_tbl = sub_from.this.sql(dialect="duckdb")
                            exists_sql = (
                                f"NOT EXISTS (SELECT 1 FROM {sub_tbl} AS _cp_b "
                                f"WHERE _cp_b.{sub_col} = {outer_col})"
                            )
                            not_node.replace(sqlglot.parse_one(exists_sql, read="duckdb"))
                            return parsed.sql(dialect="duckdb")

            # 3b. != / <> predicate dropping NULLs
            if "!=" in msg_lower or "<>" in msg_lower or "neq" in msg_lower or list(sel.find_all(exp.NEQ)):
                for neq in list(sel.find_all(exp.NEQ)):
                    if isinstance(neq.this, exp.Column):
                        col_sql = neq.this.sql(dialect="duckdb")
                        orig_sql = neq.sql(dialect="duckdb")
                        wrapped = sqlglot.parse_one(f"({col_sql} IS NULL OR {orig_sql})", read="duckdb")
                        neq.replace(wrapped)
                        return parsed.sql(dialect="duckdb")

            # 3c. INNER JOIN dropping NULL keys -> LEFT JOIN
            for j in list(sel.args.get("joins") or []):
                j_kind = (j.args.get("kind") or "").upper()
                j_side = (j.args.get("side") or "").upper()
                if j_side == "" and j_kind in ("", "INNER"):
                    j.set("side", "LEFT")
                    j.set("kind", None)
                    return parsed.sql(dialect="duckdb")
        return parsed.sql(dialect="duckdb")

    # ------------------------------------------------------------------
    # 4. DUPLICATE_KEYS: deduplicate table via SELECT DISTINCT ON (<pk>)
    # ------------------------------------------------------------------
    if ht == HazardType.DUPLICATE_KEYS:
        dup_tbl = str(ev.get("table") or (aff_tables[0] if aff_tables else "")).lower()
        key_cols = ev.get("key_columns") or aff_cols
        key_col = str(key_cols[0]).lower() if key_cols else ""
        if dup_tbl and key_col:
            for sel in _iter_all_selects(parsed):
                # Check FROM table
                from_clause = sel.args.get("from_")
                if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table):
                    if from_clause.this.name.lower() == dup_tbl:
                        alias = from_clause.this.alias or dup_tbl
                        sub_sql = f"(SELECT DISTINCT ON ({key_col}) * FROM {dup_tbl}) AS {alias}"
                        from_clause.set("this", sqlglot.parse_one(sub_sql, read="duckdb"))
                        return parsed.sql(dialect="duckdb")
                # Check JOIN tables
                for j in list(sel.args.get("joins") or []):
                    if isinstance(j.this, exp.Table) and j.this.name.lower() == dup_tbl:
                        alias = j.this.alias or dup_tbl
                        sub_sql = f"(SELECT DISTINCT ON ({key_col}) * FROM {dup_tbl}) AS {alias}"
                        j.set("this", sqlglot.parse_one(sub_sql, read="duckdb"))
                        return parsed.sql(dialect="duckdb")
        return parsed.sql(dialect="duckdb")

    # ------------------------------------------------------------------
    # 5. GRAIN_MISMATCH: roll up fine table to coarse join grain before joining
    # ------------------------------------------------------------------
    if ht == HazardType.GRAIN_MISMATCH:
        coarse_tbl = str(ev.get("coarse_table") or (aff_tables[1] if len(aff_tables) > 1 else "")).lower()
        fine_tbl = str(ev.get("fine_table") or (aff_tables[0] if aff_tables else "")).lower()
        for sel in _iter_all_selects(parsed):
            from_clause = sel.args.get("from_")
            if not (isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table)):
                continue
            if from_clause.this.name.lower() != fine_tbl:
                continue
            fine_alias = from_clause.this.alias or fine_tbl
            # Extract join keys on fine_alias from JOIN ON with coarse_tbl
            join_keys: list[str] = []
            for j in list(sel.args.get("joins") or []):
                if isinstance(j.this, exp.Table) and j.this.name.lower() == coarse_tbl:
                    if isinstance(j.args.get("on"), exp.Expression):
                        for eq in j.args["on"].find_all(exp.EQ):
                            for side in (eq.this, eq.expression):
                                if isinstance(side, exp.Column) and (side.table or "").lower() == fine_alias.lower():
                                    cname = side.name.lower()
                                    if cname not in join_keys:
                                        join_keys.append(cname)
            if join_keys:
                key_list = ", ".join(join_keys)
                # Preserve any other columns of fine_alias referenced in SELECT via MIN()
                extra_cols: list[str] = []
                for col in sel.find_all(exp.Column):
                    if (col.table or "").lower() == fine_alias.lower():
                        cname = col.name.lower()
                        if cname not in join_keys and cname not in extra_cols:
                            extra_cols.append(cname)
                # Move any WHERE filters on fine_alias into the pre-aggregated subquery
                where_clause = sel.args.get("where")
                inner_where = ""
                if isinstance(where_clause, exp.Where) and where_clause.this is not None:
                    # Strip fine_alias qualifier for inner WHERE
                    w_clone = where_clause.this.copy()
                    for col in w_clone.find_all(exp.Column):
                        if (col.table or "").lower() == fine_alias.lower():
                            col.set("table", None)
                    inner_where = f" WHERE {w_clone.sql(dialect='duckdb')}"
                    sel.set("where", None)

                agg_parts = [key_list] + [f"MIN({c}) AS {c}" for c in extra_cols]
                sub_sql = (
                    f"(SELECT {', '.join(agg_parts)} FROM {fine_tbl}{inner_where} "
                    f"GROUP BY {key_list}) AS {fine_alias}"
                )
                from_clause.set("this", sqlglot.parse_one(sub_sql, read="duckdb"))
                return parsed.sql(dialect="duckdb")
        return parsed.sql(dialect="duckdb")

    # ------------------------------------------------------------------
    # 6. FILTER_SENSITIVITY: > -> >=, < -> <=, LIKE -> ILIKE, remove inner LIMIT
    # ------------------------------------------------------------------
    if ht == HazardType.FILTER_SENSITIVITY:
        probe_type = str(ev.get("probe_kind") or ev.get("probe_type") or "").lower()
        msg_lower = finding.message.lower()

        if "boundary" in probe_type or "boundary" in msg_lower or ">" in msg_lower or "<" in msg_lower:
            for where_node in parsed.find_all(exp.Where):
                for gt in list(where_node.find_all(exp.GT)):
                    gt.replace(exp.GTE(this=gt.this.copy(), expression=gt.expression.copy()))
                for lt in list(where_node.find_all(exp.LT)):
                    lt.replace(exp.LTE(this=lt.this.copy(), expression=lt.expression.copy()))

        if "like" in probe_type or "like" in msg_lower:
            for lk in list(parsed.find_all(exp.Like)):
                lk.replace(exp.ILike(this=lk.this.copy(), expression=lk.expression.copy()))

        if "limit" in probe_type or "limit" in msg_lower:
            for subq in parsed.find_all(exp.Subquery):
                if isinstance(subq.this, exp.Select) and subq.this.args.get("limit") is not None:
                    subq.this.set("limit", None)
            if parsed.args.get("limit") is not None:
                parsed.set("limit", None)

        return parsed.sql(dialect="duckdb")

    return sql


def _repair_steps_from_certificate(
    steps: list[TaskStep],
    cert: ClaimProofCertificate,
) -> list[TaskStep]:
    """Synthesize repaired SQL or DataFrame steps from ClaimProofCertificate findings."""
    repaired = copy.deepcopy(steps)
    if not cert.hazards:
        return repaired

    has_df_merge = any(s.kind == "df_merge" for s in repaired)
    if has_df_merge:
        new_steps: list[TaskStep] = []
        hazard_types = {h.hazard_type for h in cert.hazards}
        for s in repaired:
            if s.kind == "df_merge":
                right_name = s.right_df
                if HazardType.SCD2_LEAKAGE in hazard_types and right_name:
                    filt_name = f"{right_name}_curr"
                    new_steps.append(TaskStep(kind="df_filter_current", name=filt_name, left_df=right_name))
                    s.right_df = filt_name
                if HazardType.JOIN_FANOUT in hazard_types and right_name and isinstance(s.on, str):
                    dedup_name = f"{right_name}_dedup"
                    new_steps.append(
                        TaskStep(kind="df_dedup", name=dedup_name, left_df=s.right_df, dedup_key=s.on)
                    )
                    s.right_df = dedup_name
                if HazardType.NULL_ATTRITION in hazard_types:
                    s.how = "left"
                new_steps.append(s)
            else:
                new_steps.append(s)
        return new_steps

    # SQL step repair
    for s in repaired:
        if s.kind == "sql" and s.sql:
            cur_sql = s.sql
            # Apply one repair per distinct hazard type in priority order
            seen_types: set[HazardType] = set()
            for finding in cert.hazards:
                if finding.hazard_type in seen_types:
                    continue
                seen_types.add(finding.hazard_type)
                cur_sql = _repair_sql_for_finding(cur_sql, finding)
            s.sql = cur_sql
    return repaired


def run_certificate_guided_repair(task: BenchmarkTask, max_rounds: int = 3) -> RepairOutcome:
    """Run ClaimProof + iterative CertificateGuidedRepairer on a single task."""
    sess0 = ClaimProofSession()
    try:
        task.setup(sess0)
        gt = float(sess0.adapter.execute_scalar(task.ground_truth_sql))
        val0, step0 = execute_task_steps(sess0, task.candidate_steps, run_detectors=True)
        cert0 = sess0.issue_certificate(
            claim_description=task.claim_description,
            claimed_value=val0,
            step_id=step0,
        )
        init_val = float(val0) if val0 is not None else None
        init_match = _values_exact_match(init_val, gt)
        init_verdict = cert0.verdict.value
    finally:
        sess0.close()

    if cert0.verdict == Verdict.VERIFIED:
        return RepairOutcome(
            task_id=task.task_id,
            method="CertificateGuidedRepair",
            initial_exact_match=init_match,
            repaired_exact_match=init_match,
            initial_verdict=init_verdict,
            repaired_verdict=init_verdict,
            rounds_used=0,
            initial_value=init_val,
            repaired_value=init_val,
            ground_truth_value=gt,
        )

    cur_steps = copy.deepcopy(task.candidate_steps)
    cur_cert = cert0
    cur_val = init_val
    rounds_used = 0

    for r in range(1, max_rounds + 1):
        next_steps = _repair_steps_from_certificate(cur_steps, cur_cert)
        sess = ClaimProofSession()
        try:
            task.setup(sess)
            val_r, step_r = execute_task_steps(sess, next_steps, run_detectors=True)
            cert_r = sess.issue_certificate(
                claim_description=task.claim_description,
                claimed_value=val_r,
                step_id=step_r,
            )
            cur_steps = next_steps
            cur_cert = cert_r
            cur_val = float(val_r) if val_r is not None else None
            rounds_used = r
            if cert_r.verdict == Verdict.VERIFIED:
                break
        except Exception:
            # If a rewrite failed to execute, keep previous state and stop
            break
        finally:
            sess.close()

    return RepairOutcome(
        task_id=task.task_id,
        method="CertificateGuidedRepair",
        initial_exact_match=init_match,
        repaired_exact_match=_values_exact_match(cur_val, gt),
        initial_verdict=init_verdict,
        repaired_verdict=cur_cert.verdict.value,
        rounds_used=rounds_used,
        initial_value=init_val,
        repaired_value=cur_val,
        ground_truth_value=gt,
    )


def run_unguided_retry_baseline(task: BenchmarkTask) -> RepairOutcome:
    """Baseline repair: generic syntactic retry without ClaimProof certificate diagnostics."""
    sess0 = ClaimProofSession()
    try:
        task.setup(sess0)
        gt = float(sess0.adapter.execute_scalar(task.ground_truth_sql))
        val0, step0 = execute_task_steps(sess0, task.candidate_steps, run_detectors=True)
        cert0 = sess0.issue_certificate(
            claim_description=task.claim_description,
            claimed_value=val0,
            step_id=step0,
        )
        init_val = float(val0) if val0 is not None else None
        init_match = _values_exact_match(init_val, gt)
        init_verdict = cert0.verdict.value
    finally:
        sess0.close()

    # Unguided retry: wraps final SELECT with DISTINCT and COALESCE(SUM(...), 0)
    retry_steps = copy.deepcopy(task.candidate_steps)
    for s in retry_steps:
        if s.kind == "sql" and s.sql:
            try:
                p = sqlglot.parse_one(s.sql, read="duckdb")
                if isinstance(p, exp.Select):
                    p.set("distinct", exp.Distinct())
                    s.sql = p.sql(dialect="duckdb")
            except Exception:
                pass

    sess1 = ClaimProofSession()
    try:
        task.setup(sess1)
        val1, step1 = execute_task_steps(sess1, retry_steps, run_detectors=True)
        cert1 = sess1.issue_certificate(
            claim_description=task.claim_description,
            claimed_value=val1,
            step_id=step1,
        )
        rep_val = float(val1) if val1 is not None else None
        rep_verdict = cert1.verdict.value
    except Exception:
        rep_val = init_val
        rep_verdict = init_verdict
    finally:
        sess1.close()

    return RepairOutcome(
        task_id=task.task_id,
        method="UnguidedRetry",
        initial_exact_match=init_match,
        repaired_exact_match=_values_exact_match(rep_val, gt),
        initial_verdict=init_verdict,
        repaired_verdict=rep_verdict,
        rounds_used=1,
        initial_value=init_val,
        repaired_value=rep_val,
        ground_truth_value=gt,
    )
