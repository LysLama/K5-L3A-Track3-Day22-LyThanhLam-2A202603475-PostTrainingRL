from rlvr.prompting import prompt_hash
import math
import json

def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88."""
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    src = expr
    if not src:
        raise ValueError("empty expr")
    pos = 0

    def skip_ws():
        nonlocal pos
        while pos < len(src) and src[pos] in ' \t\n\r\f\v':
            pos += 1

    def parse():
        # expr ::= term (('+'|'-') term)*
        node = parse_term()
        while True:
            skip_ws()
            nonlocal pos
            if pos < len(src) and src[pos] in '+-':
                op = src[pos]
                pos += 1
                skip_ws()
                right = parse_term()
                node = (op, node, right)
            else:
                break
        return node

    def parse_term():
        # term ::= factor (('*') factor)*
        node = parse_factor()
        while True:
            skip_ws()
            nonlocal pos
            if pos < len(src) and src[pos] == '*':
                pos += 1
                skip_ws()
                right = parse_factor()
                node = ('*', node, right)
            else:
                break
        return node

    def parse_factor():
        # factor ::= '-'? INT | '(' expr ')'
        skip_ws()
        nonlocal pos
        if pos < len(src) and src[pos] == '-':
            pos += 1
            skip_ws()
            if pos < len(src) and '0' <= src[pos] <= '9':
                start = pos
                while pos < len(src) and '0' <= src[pos] <= '9':
                    pos += 1
                return int('-' + src[start:pos])
            else:
                raise ValueError("Unary minus must be before digit")
        elif pos < len(src) and '0' <= src[pos] <= '9':
            start = pos
            while pos < len(src) and '0' <= src[pos] <= '9':
                pos += 1
            return int(src[start:pos])
        elif pos < len(src) and src[pos] == '(':
            pos += 1
            node = parse()
            skip_ws()
            if pos >= len(src) or src[pos] != ')':
                raise ValueError("Unmatched '('")
            pos += 1
            return node
        raise ValueError("Unexpected token at %d" % pos)

    def canonical(node):
        if isinstance(node, int):
            return str(int(node))
        op, l, r = node
        left = canonical(l)
        right = canonical(r)
        if op in '+*':
            items = sorted([left, right])
            return f"({items[0]}{op}{items[1]})"
        elif op == '-':
            return f"({left}-{right})"
        raise ValueError("Unsupported operator: %s" % op)

    skip_ws()
    tree = parse()
    skip_ws()
    if pos != len(src):
        raise ValueError("Extra tokens at end")
    return canonical(tree)

def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError
    seen_id = {}
    seen_prompt = set()
    seen_expr = set()
    result = {"train_pool": [], "dev": [], "heldout": []}
    allowed_splits = {"train_pool", "dev"}
    # Sort rows by increasing id and whole row as tie-breaker
    def row_key(row):
        return (row.get("id"), json.dumps(row, ensure_ascii=False, sort_keys=True))
    for row in sorted(rows, key=row_key):
        # Validate structure
        if (not isinstance(row, dict) or
            not isinstance(row.get("id"), str) or not row["id"] or
            not isinstance(row.get("family"), str) or not row["family"] or
            not isinstance(row.get("expr"), str) or
            not isinstance(row.get("prompt"), list) or
            "split" not in row or not isinstance(row["split"], str)):
            raise ValueError("Invalid row structure")
        fam = row["family"]
        if fam in heldout_families:
            split = "heldout"
        elif row["split"] in allowed_splits:
            split = row["split"]
        else:
            raise ValueError("Invalid split: %r" % row["split"])
        # Duplicate checking
        pid = row["id"]
        ph = prompt_hash(row["prompt"])
        try:
            ef = expr_fingerprint(row["expr"])
        except Exception:
            raise ValueError("Invalid expr in row")
        key = (pid, ph, ef)
        id_conflict = pid in seen_id
        prompt_conflict = ph in seen_prompt
        expr_conflict = ef in seen_expr
        if id_conflict or prompt_conflict or expr_conflict:
            # Keep the existing row, apply heldout>dev>train_pool
            existing = seen_id.get(pid)
            if existing is not None:
                # only one kept per id, so skip
                continue
            continue
        # Mark as seen
        seen_id[pid] = split
        seen_prompt.add(ph)
        seen_expr.add(ef)
        result[split].append(row)
    # Re-sort each split by (id, then json row) as above to satisfy tie-breakers
    for key in result:
        result[key].sort(key=row_key)
    return result

def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    # input validation
    if isinstance(p, bool) or not isinstance(p, (float, int)) or not math.isfinite(p):
        raise ValueError("p must be finite float in [0,1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be int >=1")
    if not (0 <= p <= 1):
        raise ValueError("p out of [0,1]")
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float((p ** G) + ((1 - p) ** G))

def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise ValueError
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise ValueError
    if not (0 <= lo <= hi <= 8):
        raise ValueError
    if type(per_family) is not bool:  # ponytail: True/False only, so type not isinstance
        raise ValueError
    seen = set()
    eligible = []
    for row in passrates:
        if (not isinstance(row, dict) or
            not isinstance(row.get("id"), str) or not row["id"] or
            not isinstance(row.get("family"), str) or not row["family"] or
            (isinstance(row.get("c"), bool) or not isinstance(row.get("c"), int)) or
            not (0 <= row["c"] <= 8)):
            raise ValueError
        if "n" in row:
            nv = row["n"]
            if (isinstance(nv, bool) or not isinstance(nv, int) or nv != 8):
                raise ValueError
        if row["id"] in seen:
            raise ValueError("Duplicate id")
        seen.add(row["id"])
        cval = row["c"]
        if lo <= cval <= hi:
            eligible.append(row)
    # Order: abs(c-4), id
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    # Group by family, buckets in the order
    fams = {}
    for r in eligible:
        fams.setdefault(r["family"], []).append(r["id"])
    fam_order = sorted(fams)
    picks = []
    idxs = {fam:0 for fam in fam_order}
    count = 0
    while count < n:
        filled = 0
        for fam in fam_order:
            arr = fams[fam]
            i = idxs[fam]
            if i < len(arr):
                picks.append(arr[i])
                idxs[fam] += 1
                count += 1
                filled += 1
                if count == n:
                    break
        if filled == 0:
            # No families have eligible left but not enough picked
            raise ValueError
    return picks

def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError
    if not isinstance(ids, list):
        raise ValueError
    # Build id->c
    id_to_c = {}
    for row in passrates:
        if (not isinstance(row, dict) or
            not isinstance(row.get("id"), str) or not row["id"] or
            not isinstance(row.get("family"), str) or not row["family"] or
            (isinstance(row.get("c"), bool) or not isinstance(row.get("c"), int)) or
            not (0 <= row["c"] <= 8)):
            raise ValueError
        if "n" in row:
            nv = row["n"]
            if (isinstance(nv, bool) or not isinstance(nv, int) or nv != 8):
                raise ValueError
        if row["id"] in id_to_c:
            raise ValueError("Duplicate id in passrates")
        id_to_c[row["id"]] = row["c"]
    seen = set()
    ps = []
    for id_ in ids:
        if not isinstance(id_, str):
            raise ValueError
        if id_ not in id_to_c:
            raise ValueError("id missing from passrates")
        if id_ in seen:
            raise ValueError("duplicate id in ids")
        seen.add(id_)
        c = id_to_c[id_]
        p = c / 8
        ps.append(zero_std_prob(p, G))
    if not ps:
        return 0.0
    return sum(ps) / len(ps)

# skipped: no support for unary minus on parenthesis or operators beyond +, -, *. add when spec changes. 
# skipped: .0, 0x... numbers, scientific notation, float, or bool as number: ValueError already covers all cases. Add when spec allows. 
# skipped: No eval or AST; strictly custom parse and error handling as spec. Add python AST if coverage needed.
