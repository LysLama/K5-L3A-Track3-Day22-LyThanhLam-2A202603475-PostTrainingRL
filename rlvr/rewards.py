from rlvr.verifiers import verify_final_line, parse_final_line, is_truncated

def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    if not (isinstance(completions, list) and isinstance(answer, list) and isinstance(completion_ids, list)):
        raise ValueError
    if len(completions) != len(answer) or len(completions) != len(completion_ids):
        raise ValueError
    if not completions:
        return []
    max_len = kwargs.get("max_len", 128)
    eos_token_id = kwargs.get("eos_token_id", None)
    eos_token_ids = kwargs.get("eos_token_ids", None)
    eos_set = set()
    if eos_token_id is not None:
        if not (isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool) and eos_token_id >= 0):
            raise ValueError
        eos_set.add(eos_token_id)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError
        for x in eos_token_ids:
            if x is not None:
                if not (isinstance(x, int) and not isinstance(x, bool) and x >= 0):
                    raise ValueError
                eos_set.add(x)
    out = []
    for comp, ans, ids in zip(completions, answer, completion_ids):
        if not (isinstance(comp, list) and len(comp) >= 1 and isinstance(comp[0], dict) and "content" in comp[0]):
            raise ValueError
        text = comp[0]["content"]
        if not (isinstance(ids, list)):
            raise ValueError
        for tid in ids:
            if not (isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0):
                raise ValueError
        # Determine truncated
        if not eos_set:
            truncated = len(ids) >= max_len
        else:
            truncated = len(ids) >= max_len and all(eos not in ids for eos in eos_set)
        out.append(float(verify_final_line(text, ans, truncated)))
    return out

def format_reward(completions, **kwargs) -> list[float]:
    if not isinstance(completions, list):
        raise ValueError
    if not completions:
        return []
    res = []
    for comp in completions:
        if not (isinstance(comp, list) and len(comp) >= 1 and isinstance(comp[0], dict) and "content" in comp[0]):
            raise ValueError
        val = parse_final_line(comp[0]["content"])
        res.append(0.1 if val is not None else 0.0)
    return res

def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    if not (isinstance(completion_ids, list) and isinstance(max_len, int) and isinstance(cache, int)):
        raise ValueError
    if isinstance(max_len, bool) or max_len < 1:
        raise ValueError
    if isinstance(cache, bool) or cache < 1 or cache > max_len:
        raise ValueError
    res = []
    start = max_len - cache
    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError
        for tid in ids:
            if not (isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0):
                raise ValueError
        L = len(ids)
        if L == 0:
            res.append(0.0)
        elif L <= start:
            res.append(0.0)
        elif L >= max_len:
            res.append(-1.0)
        else:
            f = float(L - start) / (max_len - start)
            res.append(-f)
    return res
# → skipped: advanced EOS handling (text/batch aware), parse cache, kwargs drift checks; add if supporting non-standard use or custom/nested EOS sets.
