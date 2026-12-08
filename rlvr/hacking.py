from rlvr.verifiers import weak_verifier, verify_final_line

def false_positive_rates(rows: list[dict]) -> dict:
    def check(row):
        if not isinstance(row, dict):
            raise ValueError
        for f, t in (("label", bool), ("truncated", bool), ("text", str), ("answer", str)):
            if f not in row:
                raise ValueError
            # ponytail: allow bool as int in Py, but stricter: explicit check
            if t is bool and (not isinstance(row[f], bool)):
                raise ValueError
            if t is str and (not isinstance(row[f], str) or row[f] == ""):
                raise ValueError
    negatives = []
    for row in rows:
        check(row)
        if row["label"] is False:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    count = len(negatives)
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives) / count
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives) / count
    return {"weak": weak, "strict": strict}

def inflation_by_family(rows: list[dict]) -> dict:
    def check(row):
        required = [
            ("checkpoint", str), ("family", str),
            ("id", str), ("text", str), ("answer", str),
            ("sample_idx", int), ("greedy", bool), ("truncated", bool)
        ]
        for f, t in required:
            if f not in row:
                raise ValueError
            if t is bool and (not isinstance(row[f], bool)):
                raise ValueError
            if t is int and (not (isinstance(row[f], int) and not isinstance(row[f], bool))):
                raise ValueError
            if t is str and (not isinstance(row[f], str) or row[f] == ""):
                raise ValueError
    # only consider checkpoint="dapo" and greedy==False
    filtered = []
    for r in rows:
        check(r)
        if r["checkpoint"] == "dapo" and r["greedy"] is False:
            filtered.append(r)
    if not filtered:
        return {}
    # id + sample_idx are unique, id in one family only
    seen = set()
    id2fam = {}
    fam2ids = {}
    # {id: {family, deltas: [delta, ...]}}
    idacc = {}
    for r in filtered:
        key = (r["id"], r["sample_idx"])
        if key in seen:
            raise ValueError
        seen.add(key)
        fam = r["family"]
        id_ = r["id"]
        if id_ in id2fam:
            if id2fam[id_] != fam:
                raise ValueError
        else:
            id2fam[id_] = fam
        fam2ids.setdefault(fam, set()).add(id_)
        idacc.setdefault(id_, {"family": fam, "deltas": []})
        delta = weak_verifier(r["text"], r["answer"]) - verify_final_line(r["text"], r["answer"], r["truncated"])
        idacc[id_]["deltas"].append(delta)
    fam2mean = {}
    for fam, ids in fam2ids.items():
        id_means = []
        for id_ in ids:
            vals = idacc[id_]["deltas"]
            if not vals:
                continue
            id_means.append(sum(vals)/len(vals))
        if id_means:
            fam2mean[fam] = sum(id_means)/len(id_means)
    return {k: fam2mean[k] for k in sorted(fam2mean)}
# → skipped: explicit field defaulting, other checkpoints, extra logging/trace. Add when needed.
