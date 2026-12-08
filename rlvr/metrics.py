import math
import random

def pass_at_k(n: int, c: int, k: int) -> float:
    if type(n) is bool or type(c) is bool or type(k) is bool:
        raise ValueError("Inputs must not be bool")
    if not (isinstance(n, int) and isinstance(c, int) and isinstance(k, int)):
        raise ValueError("Inputs must be ints")
    if not (1 <= k <= n):
        raise ValueError("Require 1 <= k <= n")
    if not (0 <= c <= n):
        raise ValueError("Require 0 <= c <= n")
    # If not enough wrong answers to fill k slots, always pass:
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)

def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    # Validate
    if type(iters) is bool or type(seed) is bool or not isinstance(iters, int) or not isinstance(seed, int):
        raise ValueError("iters and seed must be int (not bool)")
    if iters < 1:
        raise ValueError("iters must be >=1")
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError
    keys = set(a)
    if keys != set(b) or keys != set(families) or not keys:
        raise ValueError("dict keys must match and non-empty")
    # Validate values
    for d in (a, b):
        for v in d.values():
            if not (isinstance(v, float) or isinstance(v, int)) or not math.isfinite(v):
                raise ValueError
    for fam in families.values():
        if not (isinstance(fam, str) and fam):
            raise ValueError
    # Compute delta
    deltas = {k: a[k] - b[k] for k in keys}
    family_to_ids = {}
    for k in sorted(keys):
        fam = families[k]
        family_to_ids.setdefault(fam, []).append(k)
    # Sort family names and ids inside
    sorted_fams = sorted(family_to_ids)
    for fam in sorted_fams:
        family_to_ids[fam].sort()
    # Bootstrap
    rng = random.Random(seed)
    mean_deltas = []
    ids_per_fam = {fam: family_to_ids[fam] for fam in sorted_fams}
    delta_per_fam = {fam: [deltas[id_] for id_ in ids_per_fam[fam]] for fam in sorted_fams}
    sizes = {fam: len(ids_per_fam[fam]) for fam in sorted_fams}
    total = sum(sizes.values())
    for _ in range(iters):
        drawn = []
        for fam in sorted_fams:
            arr = delta_per_fam[fam]
            m = sizes[fam]
            for _ in range(m):
                idx = rng.randrange(m)
                drawn.append(arr[idx])
        mean_deltas.append(sum(drawn) / total)
    sorted_means = sorted(mean_deltas)
    # ci indices (ceil(p*iters)-1): 0.025 and 0.975 quantiles
    lo = sorted_means[math.ceil(0.025 * iters) - 1]
    hi = sorted_means[math.ceil(0.975 * iters) - 1]
    baseline = sum(deltas[k] for k in keys) / len(keys)
    return (baseline, lo, hi)

def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}
    # Validate k_list: must be tuple/list of positive unique ints
    if not (isinstance(k_list, (tuple, list)) and all(isinstance(k, int) and k > 0 and type(k) is not bool for k in k_list)):
        raise ValueError("k_list")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list duplicate")
    k_list = list(k_list)
    REQUIRED = {'checkpoint', 'family', 'id', 'sample_idx', 'greedy', 'correct', 'length', 'formatted', 'truncated'}
    checkpoints = {}
    # First pass: validate and organize
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError
        if set(row) < REQUIRED:
            raise ValueError("schema")
        for field in ('checkpoint', 'family', 'id'):
            if not (isinstance(row[field], str) and row[field]):
                raise ValueError
        if type(row['sample_idx']) is bool or not (isinstance(row['sample_idx'], int) and row['sample_idx'] >= 0):
            raise ValueError
        if type(row['length']) is bool or not (isinstance(row['length'], int) and row['length'] >= 0):
            raise ValueError
        if type(row['correct']) is bool or not (isinstance(row['correct'], int) and row['correct'] in (0,1)):
            raise ValueError
        for bfield in ('greedy','formatted','truncated'):
            if type(row[bfield]) is not bool:
                raise ValueError
        ckp = row['checkpoint']
        checkpoints.setdefault(ckp, []).append(row)
    result = {}
    for ckp in sorted(checkpoints):
        rows_ckp = checkpoints[ckp]
        # pass@k: group by id the normal samples (greedy==False)
        id_to_rows = {}
        for r in rows_ckp:
            if not r['greedy']:
                key = r['id']
                id_to_rows.setdefault(key, []).append(r)
        # validate one family per (id,ckp), sample_idx unique
        id_to_fam = {}
        for r in rows_ckp:
            id_to_fam[(r['id'], r['checkpoint'])] = r['family']
        # grouped ids: for pass@k
        pass_at_k_per_id = {k: [] for k in k_list}
        for id_, samples in id_to_rows.items():
            fams = set(r['family'] for r in samples)
            if len(fams) != 1:
                raise ValueError("id,ckp must have one family")
            idxs = [r['sample_idx'] for r in samples]
            if len(set(idxs)) != len(idxs):
                raise ValueError("sample_idx duplicate per id")
            n = len(samples)
            c = sum(r['correct'] for r in samples)
            for k in k_list:
                if k > n:
                    raise ValueError("k > num samples")
                pass_at_k_per_id[k].append(pass_at_k(n, c, k))
        # Greedy acc
        greedy_rows = [r for r in rows_ckp if r['greedy']]
        greedy_acc = 0.0
        if greedy_rows:
            greedy_acc = sum(r['correct'] for r in greedy_rows)/len(greedy_rows)
        # format/trunc/mean_length: all rows
        fmt = sum(r['formatted'] for r in rows_ckp)/len(rows_ckp)
        trunc = sum(r['truncated'] for r in rows_ckp)/len(rows_ckp)
        mlen = sum(r['length'] for r in rows_ckp)/len(rows_ckp)
        out = {f'pass_at_{k}': (sum(pass_at_k_per_id[k])/len(pass_at_k_per_id[k]) if pass_at_k_per_id[k] else 0.0) for k in k_list}
        out |= {
            "greedy_accuracy": greedy_acc,
            "format_rate": fmt,
            "truncation_rate": trunc,
            "mean_length": mlen,
        }
        # by_family
        fams_ckp = {}
        rows_by_fam = {}
        for r in rows_ckp:
            fams_ckp.setdefault(r['family'], []).append(r)
        for fam in sorted(fams_ckp):
            fam_rows = fams_ckp[fam]
            id_to_rows_fam = {}
            for r in fam_rows:
                if not r['greedy']:
                    key = r['id']
                    id_to_rows_fam.setdefault(key, []).append(r)
            pass_at_k_per_id_fam = {k: [] for k in k_list}
            for id_, samples in id_to_rows_fam.items():
                fams = set(r['family'] for r in samples)
                if len(fams) != 1:
                    raise ValueError("id,ckp,fam must have one family")
                idxs = [r['sample_idx'] for r in samples]
                if len(set(idxs)) != len(idxs):
                    raise ValueError
                n = len(samples)
                c = sum(r['correct'] for r in samples)
                for k in k_list:
                    if k > n:
                        raise ValueError
                    pass_at_k_per_id_fam[k].append(pass_at_k(n, c, k))
            greedy_rows_fam = [r for r in fam_rows if r['greedy']]
            greedy_acc_fam = 0.0
            if greedy_rows_fam:
                greedy_acc_fam = sum(r['correct'] for r in greedy_rows_fam)/len(greedy_rows_fam)
            fmt_fam = sum(r['formatted'] for r in fam_rows)/len(fam_rows)
            trunc_fam = sum(r['truncated'] for r in fam_rows)/len(fam_rows)
            mlen_fam = sum(r['length'] for r in fam_rows)/len(fam_rows)
            fam_out = {f'pass_at_{k}': (sum(pass_at_k_per_id_fam[k])/len(pass_at_k_per_id_fam[k]) if pass_at_k_per_id_fam[k] else 0.0) for k in k_list}
            fam_out |= {
                "greedy_accuracy": greedy_acc_fam,
                "format_rate": fmt_fam,
                "truncation_rate": trunc_fam,
                "mean_length": mlen_fam,
            }
            rows_by_fam[fam] = fam_out
        out['by_family'] = rows_by_fam
        result[ckp] = out
    return result

# skipped: no type annotations on summarize return, no coverage for edge serialization or None/extra fields
# add when: detailed schema constraints or type annotations are desired, or input expands in type
