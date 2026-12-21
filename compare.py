"""두 실험 결과를 같은 문항끼리 짝지어 비교한다 (McNemar 정확 검정).

  python compare.py results/A.jsonl results/B.jsonl
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path


def load(path):
    return {r["id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ids = sorted(set(a) & set(b))
    a_only = [i for i in ids if a[i]["correct"] and not b[i]["correct"]]
    b_only = [i for i in ids if b[i]["correct"] and not a[i]["correct"]]
    n = len(a_only) + len(b_only)
    # 두 변형이 같다면 엇갈린 문항은 반반으로 나뉜다. 그 가정에서 이만큼 치우칠 확률(양측).
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(len(a_only), len(b_only)) + 1)) / 2 ** n) if n else 1.0

    print(f"공통 문항 {len(ids)}개")
    print(f"A 정답률: {100 * sum(a[i]['correct'] for i in ids) / len(ids):.1f}%   ({sys.argv[1]})")
    print(f"B 정답률: {100 * sum(b[i]['correct'] for i in ids) / len(ids):.1f}%   ({sys.argv[2]})")
    print(f"A만 맞힘 {len(a_only)}개: {', '.join(a_only) or '-'}")
    print(f"B만 맞힘 {len(b_only)}개: {', '.join(b_only) or '-'}")
    print(f"p값: {p:.3f}  ->  {'차이가 유의함' if p < 0.05 else '우연일 수 있는 차이 (유의하지 않음)'}")

    cats = defaultdict(lambda: [0, 0, 0])
    for i in ids:
        c = cats[a[i]["category"]]
        c[0] += a[i]["correct"]
        c[1] += b[i]["correct"]
        c[2] += 1
    print("\n유형별 (A -> B)")
    for cat, (x, y, t) in cats.items():
        mark = "  <- 하락" if y < x else ""
        print(f"{cat}: {x}/{t} -> {y}/{t}{mark}")


if __name__ == "__main__":
    main()
