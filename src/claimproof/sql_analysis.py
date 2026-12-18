"""SQL AST analysis using sqlglot for provenance extraction and hazard detection."""

from __future__ import annotations

from typing import Any

import sqlglot
from sqlglot import exp

from claimproof.models import (
    AggregateInfo,
    JoinEdge,
    PredicateInfo,
    SQLAnalysis,
)

SCD2_TEMPORAL_HINTS = {
    "valid_from",
    "valid_to",
    "effective_from",
    "effective_to",
    "effective_start",
    "effective_end",
    "start_date",
    "end_date",
    "valid_start",
    "valid_end",
    "eff_from",
    "eff_to",
}

AGG_EXPR_TYPES = (exp.Sum, exp.Count, exp.Avg, exp.Min, exp.Max)


def _normalize_ident(name: str | None) -> str:
    if not name:
        return ""
    return name.strip().strip('"').strip("`").lower()


def _extract_literal(node: exp.Expression) -> Any:
    if isinstance(node, exp.Literal):
        if node.is_int:
            return int(node.this)
        if node.is_number:
            return float(node.this)
        return str(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        val = _extract_literal(node.this)
        if isinstance(val, (int, float)):
            return -val
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Cast):
        return _extract_literal(node.this)
    return node.sql()


def _table_name_of(table_expr: exp.Table) -> str:
    parts = [p for p in [table_expr.catalog, table_expr.db, table_expr.name] if p]
    return ".".join(_normalize_ident(p) for p in parts)


def _extract_select_from_statement(parsed: exp.Expression) -> tuple[str, str | None, bool, exp.Expression | None]:
    """Return (statement_type, target_table, is_temp_target, query_expr)."""
    if isinstance(parsed, exp.Create):
        kind = (parsed.args.get("kind") or "").upper()
        props = parsed.args.get("properties")
        is_temp = False
        if props:
            for p in props.expressions:
                if isinstance(p, exp.TemporaryProperty):
                    is_temp = True
        if "TEMPORARY" in kind or "TEMP" in kind:
            is_temp = True
        target = parsed.this
        target_name = None
        if isinstance(target, exp.Schema) and isinstance(target.this, exp.Table):
            target_name = _table_name_of(target.this)
        elif isinstance(target, exp.Table):
            target_name = _table_name_of(target)
        stmt_type = "CREATE_VIEW" if "VIEW" in kind else "CREATE_TABLE"
        query_expr = parsed.expression if isinstance(parsed.expression, (exp.Query,)) else None
        return stmt_type, target_name, is_temp, query_expr

    if isinstance(parsed, exp.Insert):
        target = parsed.this
        target_name = None
        if isinstance(target, exp.Schema) and isinstance(target.this, exp.Table):
            target_name = _table_name_of(target.this)
        elif isinstance(target, exp.Table):
            target_name = _table_name_of(target)
        query_expr = parsed.expression if isinstance(parsed.expression, exp.Query) else None
        return "INSERT", target_name, False, query_expr

    if isinstance(parsed, exp.Query):
        return "SELECT", None, False, parsed

    return "OTHER", None, False, None


def _collect_predicates(
    expr: exp.Expression | None,
    clause: str,
    aliases: dict[str, str],
) -> list[PredicateInfo]:
    if expr is None:
        return []
    preds: list[PredicateInfo] = []

    def _resolve_col(col_expr: exp.Expression) -> tuple[str | None, str | None]:
        if isinstance(col_expr, exp.Column):
            tbl = _normalize_ident(col_expr.table) or None
            if tbl and tbl in aliases:
                tbl = aliases[tbl]
            return _normalize_ident(col_expr.name), tbl
        return None, None

    def _walk(node: exp.Expression) -> None:
        if isinstance(node, (exp.And, exp.Or, exp.Paren)):
            for child in node.iter_expressions():
                _walk(child)
            return

        if isinstance(node, exp.Not):
            inner = node.this
            if isinstance(inner, exp.In):
                col, tbl = _resolve_col(inner.this)
                subq = inner.args.get("query")
                is_subq = subq is not None
                subq_sql = subq.sql() if subq is not None else None
                preds.append(
                    PredicateInfo(
                        clause=clause,
                        operator="NOT IN",
                        column=col,
                        table_ref=tbl,
                        literal_value=None if is_subq else [_extract_literal(e) for e in inner.expressions],
                        expression_sql=node.sql(),
                        is_subquery=is_subq,
                        subquery_sql=subq_sql,
                    )
                )
                return
            if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
                col, tbl = _resolve_col(inner.this)
                preds.append(
                    PredicateInfo(
                        clause=clause,
                        operator="IS NOT NULL",
                        column=col,
                        table_ref=tbl,
                        expression_sql=node.sql(),
                    )
                )
                return
            _walk(inner)
            return

        if isinstance(node, exp.In):
            col, tbl = _resolve_col(node.this)
            subq = node.args.get("query")
            is_subq = subq is not None
            preds.append(
                PredicateInfo(
                    clause=clause,
                    operator="IN",
                    column=col,
                    table_ref=tbl,
                    literal_value=None if is_subq else [_extract_literal(e) for e in node.expressions],
                    expression_sql=node.sql(),
                    is_subquery=is_subq,
                    subquery_sql=subq.sql() if subq is not None else None,
                )
            )
            return

        if isinstance(node, exp.Between):
            col, tbl = _resolve_col(node.this)
            preds.append(
                PredicateInfo(
                    clause=clause,
                    operator="BETWEEN",
                    column=col,
                    table_ref=tbl,
                    literal_value=[_extract_literal(node.args.get("low")), _extract_literal(node.args.get("high"))],
                    expression_sql=node.sql(),
                )
            )
            return

        if isinstance(node, exp.Is):
            col, tbl = _resolve_col(node.this)
            op = "IS NULL" if isinstance(node.expression, exp.Null) else "IS"
            preds.append(
                PredicateInfo(
                    clause=clause,
                    operator=op,
                    column=col,
                    table_ref=tbl,
                    literal_value=_extract_literal(node.expression),
                    expression_sql=node.sql(),
                )
            )
            return

        op_map: dict[type[exp.Expression], str] = {
            exp.EQ: "=",
            exp.NEQ: "!=",
            exp.GT: ">",
            exp.GTE: ">=",
            exp.LT: "<",
            exp.LTE: "<=",
            exp.Like: "LIKE",
            exp.ILike: "ILIKE",
        }
        for cls, op_str in op_map.items():
            if isinstance(node, cls):
                col, tbl = _resolve_col(node.this)
                lit = None
                if col is not None and not isinstance(node.expression, exp.Column):
                    lit = _extract_literal(node.expression)
                elif col is None and isinstance(node.expression, exp.Column):
                    col, tbl = _resolve_col(node.expression)
                    lit = _extract_literal(node.this)
                preds.append(
                    PredicateInfo(
                        clause=clause,
                        operator=op_str,
                        column=col,
                        table_ref=tbl,
                        literal_value=lit,
                        expression_sql=node.sql(),
                    )
                )
                return

    _walk(expr)
    return preds


def _has_temporal_join_condition(on_expr: exp.Expression | None) -> bool:
    if on_expr is None:
        return False
    sql_lower = on_expr.sql().lower()
    has_between = any(True for _ in on_expr.find_all(exp.Between))
    has_range_ops = (
        any(True for _ in on_expr.find_all(exp.GTE, exp.GT))
        and any(True for _ in on_expr.find_all(exp.LTE, exp.LT))
    )
    mentions_temporal_col = any(h in sql_lower for h in SCD2_TEMPORAL_HINTS)
    return (has_between or has_range_ops) and mentions_temporal_col


def _extract_joins(select_expr: exp.Select, aliases: dict[str, str]) -> list[JoinEdge]:
    joins: list[JoinEdge] = []
    from_clause = select_expr.args.get("from_") or select_expr.args.get("from")
    if from_clause is None:
        return joins

    # Track the base (leftmost) table and all tables seen so far
    base_expr = from_clause.this
    if isinstance(base_expr, exp.Table):
        base_table = _table_name_of(base_expr)
        base_alias = _normalize_ident(base_expr.alias) or base_table
    elif isinstance(base_expr, exp.Subquery):
        base_alias = _normalize_ident(base_expr.alias) or "subquery_0"
        base_table = base_alias
    else:
        base_table = _normalize_ident(base_expr.sql())
        base_alias = base_table

    seen_aliases: dict[str, str] = {base_alias: base_table}

    for j in select_expr.args.get("joins") or []:
        if not isinstance(j, exp.Join):
            continue
        right_expr = j.this
        if isinstance(right_expr, exp.Table):
            right_table = _table_name_of(right_expr)
            right_alias = _normalize_ident(right_expr.alias) or right_table
        elif isinstance(right_expr, exp.Subquery):
            right_alias = _normalize_ident(right_expr.alias) or f"subquery_{len(seen_aliases)}"
            right_table = right_alias
        else:
            right_table = _normalize_ident(right_expr.sql())
            right_alias = right_table

        side = (j.args.get("side") or "").upper()
        kind = (j.args.get("kind") or "").upper()
        if kind == "CROSS":
            join_type = "CROSS"
        elif side in ("LEFT", "RIGHT", "FULL"):
            join_type = side
        else:
            join_type = "INNER"

        on_expr = j.args.get("on")
        using_cols = j.args.get("using") or []

        left_keys: list[str] = []
        right_keys: list[str] = []
        chosen_left_alias = base_alias
        chosen_left_table = base_table

        if using_cols:
            for col in using_cols:
                cname = _normalize_ident(col.name if isinstance(col, exp.Identifier) else col.sql())
                left_keys.append(cname)
                right_keys.append(cname)
        elif on_expr is not None:
            for eq in on_expr.find_all(exp.EQ):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                    lt = _normalize_ident(eq.this.table)
                    rt = _normalize_ident(eq.expression.table)
                    lc = _normalize_ident(eq.this.name)
                    rc = _normalize_ident(eq.expression.name)
                    if rt == right_alias or (rt and aliases.get(rt) == right_table):
                        left_keys.append(lc)
                        right_keys.append(rc)
                        if lt and lt in seen_aliases:
                            chosen_left_alias = lt
                            chosen_left_table = seen_aliases[lt]
                    elif lt == right_alias or (lt and aliases.get(lt) == right_table):
                        left_keys.append(rc)
                        right_keys.append(lc)
                        if rt and rt in seen_aliases:
                            chosen_left_alias = rt
                            chosen_left_table = seen_aliases[rt]
                    else:
                        left_keys.append(lc)
                        right_keys.append(rc)

        joins.append(
            JoinEdge(
                left_table=chosen_left_table,
                left_alias=chosen_left_alias,
                right_table=right_table,
                right_alias=right_alias,
                join_type=join_type,
                left_keys=left_keys,
                right_keys=right_keys,
                condition_sql=on_expr.sql() if on_expr is not None else "",
                has_temporal_predicate=_has_temporal_join_condition(on_expr),
            )
        )
        seen_aliases[right_alias] = right_table

    return joins


def analyze_sql(sql: str, dialect: str = "duckdb") -> SQLAnalysis:
    """Parse and analyze a SQL statement with sqlglot."""
    parsed = sqlglot.parse_one(sql, read=dialect)
    normalized_sql = parsed.sql(dialect=dialect)
    stmt_type, target_table, is_temp_target, query_expr = _extract_select_from_statement(parsed)

    ctes: list[str] = []
    cte_sql_map: dict[str, str] = {}
    cte_dependencies: dict[str, list[str]] = {}
    source_tables: list[str] = []
    aliases: dict[str, str] = {}
    joins: list[JoinEdge] = []
    predicates: list[PredicateInfo] = []
    group_by_columns: list[str] = []
    aggregates: list[AggregateInfo] = []
    window_functions: list[str] = []
    projections: list[str] = []
    column_lineage: dict[str, list[str]] = {}
    has_limit = False
    limit_value: int | None = None
    has_distinct = False

    if query_expr is not None:
        # Extract CTEs first
        with_clause = query_expr.args.get("with_") or query_expr.args.get("with")
        cte_set: set[str] = set()
        if with_clause is not None:
            for cte in with_clause.expressions:
                if isinstance(cte, exp.CTE):
                    cte_name = _normalize_ident(cte.alias)
                    ctes.append(cte_name)
                    cte_set.add(cte_name)
                    cte_sql_map[cte_name] = cte.this.sql(dialect=dialect)
                    deps: list[str] = []
                    for tbl in cte.this.find_all(exp.Table):
                        tname = _table_name_of(tbl)
                        if tname and tname not in deps:
                            deps.append(tname)
                    cte_dependencies[cte_name] = deps

        # Collect all referenced tables & aliases across the query
        for tbl in query_expr.find_all(exp.Table):
            tname = _table_name_of(tbl)
            if not tname:
                continue
            alias = _normalize_ident(tbl.alias) or tname
            aliases[alias] = tname
            aliases[tname] = tname
            if tname not in cte_set and tname not in source_tables:
                source_tables.append(tname)

        # Analyze main SELECT (or Union branches)
        select_nodes: list[exp.Select] = []
        if isinstance(query_expr, exp.Select):
            select_nodes.append(query_expr)
        elif isinstance(query_expr, exp.Union):
            for s in query_expr.find_all(exp.Select):
                # Only top-level union branches, not deep subqueries
                if s.parent is query_expr or isinstance(s.parent, exp.Union):
                    select_nodes.append(s)

        for sel in select_nodes:
            if sel.args.get("distinct") is not None:
                has_distinct = True

            # Joins
            joins.extend(_extract_joins(sel, aliases))

            # Predicates: WHERE, HAVING, JOIN ON
            where = sel.args.get("where")
            if isinstance(where, exp.Where):
                predicates.extend(_collect_predicates(where.this, "WHERE", aliases))

            having = sel.args.get("having")
            if isinstance(having, exp.Having):
                predicates.extend(_collect_predicates(having.this, "HAVING", aliases))

            for j in sel.args.get("joins") or []:
                if isinstance(j, exp.Join) and j.args.get("on") is not None:
                    predicates.extend(_collect_predicates(j.args.get("on"), "ON", aliases))

            # GROUP BY
            group = sel.args.get("group")
            if isinstance(group, exp.Group):
                for g_expr in group.expressions:
                    if isinstance(g_expr, exp.Column):
                        group_by_columns.append(_normalize_ident(g_expr.name))
                    else:
                        group_by_columns.append(g_expr.sql(dialect=dialect).lower())

            # LIMIT
            limit = sel.args.get("limit")
            if isinstance(limit, exp.Limit) and limit.expression is not None:
                has_limit = True
                lit = _extract_literal(limit.expression)
                if isinstance(lit, int):
                    limit_value = lit

            # Projections, Aggregates, Windows, Column Lineage
            for proj in sel.expressions:
                proj_sql = proj.sql(dialect=dialect)
                projections.append(proj_sql)
                out_name = (
                    _normalize_ident(proj.alias)
                    if isinstance(proj, exp.Alias)
                    else (
                        _normalize_ident(proj.name)
                        if isinstance(proj, exp.Column)
                        else proj_sql.lower()
                    )
                )

                # Column lineage
                src_cols: list[str] = []
                for c in proj.find_all(exp.Column):
                    tref = _normalize_ident(c.table)
                    tresolved = aliases.get(tref, tref) if tref else ""
                    cname = _normalize_ident(c.name)
                    ref = f"{tresolved}.{cname}" if tresolved else cname
                    if ref not in src_cols:
                        src_cols.append(ref)
                column_lineage[out_name] = src_cols

                # Window functions
                for win in proj.find_all(exp.Window):
                    window_functions.append(win.sql(dialect=dialect))

                # Aggregates (skip those inside Window functions)
                for agg in proj.find_all(*AGG_EXPR_TYPES):
                    if agg.find_ancestor(exp.Window) is not None:
                        continue
                    inner = agg.this
                    is_distinct = False
                    if isinstance(inner, exp.Distinct):
                        is_distinct = True
                        inner = inner.expressions[0] if inner.expressions else None
                    col_name = None
                    tbl_ref = None
                    if isinstance(inner, exp.Column):
                        col_name = _normalize_ident(inner.name)
                        t = _normalize_ident(inner.table)
                        tbl_ref = aliases.get(t, t) if t else None
                    elif isinstance(inner, exp.Star):
                        col_name = "*"
                    elif inner is not None:
                        # Handle expressions like SUM(o.price * o.qty)
                        cols = list(inner.find_all(exp.Column))
                        if cols:
                            col_name = _normalize_ident(cols[0].name)
                            t = _normalize_ident(cols[0].table)
                            tbl_ref = aliases.get(t, t) if t else None

                    aggregates.append(
                        AggregateInfo(
                            func=agg.sql_name().upper(),
                            column=col_name,
                            table_ref=tbl_ref,
                            distinct=is_distinct,
                            alias=out_name,
                            expression_sql=agg.sql(dialect=dialect),
                        )
                    )

    return SQLAnalysis(
        raw_sql=sql,
        normalized_sql=normalized_sql,
        statement_type=stmt_type,
        target_table=target_table,
        is_temp_target=is_temp_target,
        ctes=ctes,
        cte_sql_map=cte_sql_map,
        cte_dependencies=cte_dependencies,
        source_tables=source_tables,
        table_aliases=aliases,
        joins=joins,
        predicates=predicates,
        group_by_columns=group_by_columns,
        aggregates=aggregates,
        window_functions=window_functions,
        projections=projections,
        column_lineage=column_lineage,
        has_limit=has_limit,
        limit_value=limit_value,
        has_distinct=has_distinct,
    )
