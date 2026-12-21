"""저장된 답변을 다시 채점한다. 챗봇은 다시 부르지 않으므로 채점기만 바꿔 비교할 때 쓴다.

  python rejudge.py results/A.jsonl [--ids G033,G040]   ->  results/A.rejudge-v2.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from evaluate import HERE, JUDGE_VERSION, judge, score


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ids")
    args = ap.parse_args()
    gold = {json.loads(l)["id"]: json.loads(l)
            for l in (HERE / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    src = Path(args.path)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids.split(",")]
    out = src.with_name(f"{src.stem}.rejudge-{JUDGE_VERSION}.jsonl")
    changed = 0
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            new = {**r, **score(gold[r["id"]], judge(gold[r["id"]], r["answer"]))}
            f.write(json.dumps(new, ensure_ascii=False) + "\n")
            flip = "" if new["correct"] == r["correct"] else "  <- 바뀜"
            changed += bool(flip)
            print(f"{r['id']}  이전 {'O' if r['correct'] else 'X'} -> 지금 {'O' if new['correct'] else 'X'}"
                  f"  ({new['judged_action']}){flip}" + (f"  근거없음: {new['unsupported']}" if new["unsupported"] else ""))
    ok = sum(json.loads(l)["correct"] for l in out.read_text(encoding="utf-8").splitlines())
    print(f"\n{len(rows)}개 중 정답 {ok}개, 판정이 바뀐 것 {changed}개 -> {out.name}")


if __name__ == "__main__":
    main()
