# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Platform Q.ai
import ast, json, re, statistics, sys, time, urllib.request

BASE, LABEL = sys.argv[1], sys.argv[2]

PROBLEMS = [
    ("lru_cache", "Implement class LRUCache(capacity: int) with get(key)->int (-1 if missing) and put(key, value). Python code only.",
     "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4"),
    ("merge_intervals", "Implement merge_intervals(intervals: list[list[int]]) -> list[list[int]] merging overlapping intervals sorted by start. Python code only.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]; assert merge_intervals([[1,4],[4,5]])==[[1,5]]; assert merge_intervals([])==[]"),
    ("edit_distance", "Implement edit_distance(a: str, b: str) -> int returning Levenshtein distance. Python code only.",
     "assert edit_distance(\"horse\",\"ros\")==3; assert edit_distance(\"intention\",\"execution\")==5; assert edit_distance(\"\",\"abc\")==3"),
    ("toposort", "Implement topo_sort(n: int, edges: list[tuple[int,int]]) -> list[int] returning valid topological order of 0..n-1 or [] if cycle. Python code only.",
     "o=topo_sort(4,[(0,1),(0,2),(1,3),(2,3)]); assert set(o)=={0,1,2,3} and o.index(0)<o.index(1)<o.index(3) and o.index(2)<o.index(3); assert topo_sort(2,[(0,1),(1,0)])==[]"),
    ("dijkstra", "Implement shortest_path(n: int, edges: list[tuple[int,int,int]], src: int, dst: int) -> int returning shortest distance (-1 if unreachable) for non-negative directed weights. Python code only.",
     "assert shortest_path(4,[(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)],0,3)==4; assert shortest_path(3,[(0,1,1)],0,2)==-1"),
    ("valid_parens", "Implement is_valid_brackets(s: str) -> bool checking balanced (), [], {}. Python code only.",
     "assert is_valid_brackets(\"({[]})\") is True; assert is_valid_brackets(\"([)]\") is False; assert is_valid_brackets(\"\") is True"),
    ("lis", "Implement lis_length(nums: list[int]) -> int returning length of strictly longest increasing subsequence in O(n log n). Python code only.",
     "assert lis_length([10,9,2,5,3,7,101,18])==4; assert lis_length([0,1,0,3,2,3])==4; assert lis_length([7,7,7])==1"),
    ("trie", "Implement class Trie with insert(word: str), search(word: str)->bool, starts_with(prefix: str)->bool. Python code only.",
     "t=Trie(); t.insert(\"apple\"); assert t.search(\"apple\") and not t.search(\"app\") and t.starts_with(\"app\"); t.insert(\"app\"); assert t.search(\"app\")"),
    ("kmp", "Implement str_find(haystack: str, needle: str) -> int returning first index or -1 using KMP. Python code only.",
     "assert str_find(\"ababcabcabababd\",\"ababd\")==10; assert str_find(\"hello\",\"ll\")==2; assert str_find(\"abc\",\"d\")==-1; assert str_find(\"abc\",\"\")==0"),
    ("median_two", "Implement median_sorted(a: list[int], b: list[int]) -> float returning median of two sorted arrays. Python code only.",
     "assert median_sorted([1,3],[2])==2.0; assert median_sorted([1,2],[3,4])==2.5; assert median_sorted([],[1])==1.0"),
    ("rle", "Implement rle_encode(s: str) -> str and rle_decode(s: str) -> str where \"aaabbc\" -> \"3a2b1c\" and back. Python code only.",
     "assert rle_encode(\"aaabbc\")==\"3a2b1c\" and rle_decode(\"3a2b1c\")==\"aaabbc\" and rle_decode(rle_encode(\"a\"*12+\"z\"))==\"a\"*12+\"z\""),
    ("lca_bst", "Implement build_bst_and_lca(vals: list[int], p: int, q: int) -> int inserting vals sequentially into a BST and returning value of lowest common ancestor of p and q. Python code only.",
     "assert build_bst_and_lca([6,2,8,0,4,7,9,3,5],2,8)==6; assert build_bst_and_lca([6,2,8,0,4,7,9,3,5],2,4)==2"),
    ("coin_change", "Implement min_coins(coins: list[int], amount: int) -> int returning fewest coins to make amount or -1. Python code only.",
     "assert min_coins([1,2,5],11)==3; assert min_coins([2],3)==-1; assert min_coins([1],0)==0"),
    ("word_break", "Implement word_break(s: str, word_dict: list[str]) -> bool. Python code only.",
     "assert word_break(\"leetcode\",[\"leet\",\"code\"]) is True; assert word_break(\"catsandog\",[\"cats\",\"dog\",\"sand\",\"and\",\"cat\"]) is False"),
    ("eval_rpn", "Implement eval_rpn(tokens: list[str]) -> int evaluating Reverse Polish Notation with integer division truncating toward zero. Python code only.",
     "assert eval_rpn([\"2\",\"1\",\"+\",\"3\",\"*\"])==9; assert eval_rpn([\"4\",\"13\",\"5\",\"/\",\"+\"])==6; assert eval_rpn([\"10\",\"6\",\"9\",\"3\",\"+\",\"-11\",\"*\",\"/\",\"*\",\"17\",\"+\",\"5\",\"+\"])==22"),
    ("json_flatten", "Implement flatten_dict(d: dict, sep: str = \".\") -> dict flattening nested dicts into sep-joined keys (leaving lists/scalars intact). Python code only.",
     "assert flatten_dict({\"a\":{\"b\":{\"c\":1},\"d\":2},\"e\":[3,4]})=={\"a.b.c\":1,\"a.d\":2,\"e\":[3,4]}"),
]

def call(prompt):
    body = {
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0,
        "stream": True,
        "chat_template_kwargs": {"reasoning_effort": 0.0},
        "vllm_xargs": {"think_nudge": "off"},
        "stream_options": {"include_usage": True},
    }
    r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    f = l = None; u = None; content = []
    with urllib.request.urlopen(r, timeout=180) as resp:
        for raw in resp:
            s = raw.decode().strip()
            if not s.startswith("data: ") or s == "data: [DONE]": continue
            j = json.loads(s[6:])
            if j.get("usage"): u = j["usage"]
            for c in j.get("choices", []):
                d = c.get("delta", {})
                ch = d.get("content") or ""
                if ch or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    if f is None: f = now
                    l = now
                if ch: content.append(ch)
    txt = "".join(content).strip()
    m = re.findall(r"```(?:python)?\n(.*?)```", txt, flags=re.S)
    code = m[0] if m else txt
    return code, u["completion_tokens"], max(l - f, 1e-6)

passed = 0
fails = []
tps_list = []
for name, prompt, test in PROBLEMS:
    code, ct, ds = call(prompt)
    tps_list.append(ct / ds)
    ns = {}
    try:
        exec(compile(code, f"<{name}>", "exec"), ns)
        exec(compile(test, f"<test_{name}>", "exec"), ns)
        passed += 1
    except Exception as e:
        fails.append(f"{name}:{type(e).__name__}({str(e)[:40]})")

print(f"CODE-EVAL {LABEL:18s}: pass={passed}/{len(PROBLEMS)} ({100*passed/len(PROBLEMS):.1f}%) | median_tps={statistics.median(tps_list):.1f} mean_tps={statistics.mean(tps_list):.1f} | fails={fails}")
