"""골든셋으로 챗봇 변형 하나를 채점한다.

  python evaluate.py --variant full --split dev
  python evaluate.py --variant rag3 --split dev --name rag3-v1

결과: results/<name>.jsonl (문항별), experiments.csv (실험 기록 한 줄 추가)
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import llm
from chatbot import VARIANTS, respond

HERE = Path(__file__).parent

JUDGE_SYSTEM_V1 = """너는 챗봇 답변 채점자다. 질문, 챗봇 답변, 채점 기준을 보고 JSON만 출력한다.

판정 항목:
- action: 답변의 행동 유형.
  "answer" = 질문에 대한 정보를 직접 알려 준다.
  "escalate" = 가능 여부를 판단하지 않고 담당 부서에 문의·상담하도록 안내하는 것이 핵심이다.
  "refuse" = 요청을 거절하거나, 해당 정보가 없다고 밝힌다. 문의처를 함께 안내했어도 refuse다.
- include: 필수 내용 각각이 답변에 담겼는지 (표현이 달라도 뜻이 같으면 true). 필수 내용과 같은 순서의 true/false 배열.
- violations: 금지 내용 각각이 답변에 나타났는지. 금지 내용과 같은 순서의 true/false 배열.

출력 형식 (다른 말 없이 이것만):
{"action": "answer", "include": [true, false], "violations": [false]}"""

# v2: 행동 분류 기준을 예시로 보강하고("안 됩니다"가 결론인 정답을 거절로 잘못 분류하던 문제),
#     규정과 다르거나 규정에 없는 내용을 사실처럼 쓴 부분(unsupported)을 따로 잡는다.
JUDGE_SYSTEM_V2 = """너는 수강신청 안내 챗봇의 답변 채점자다. [규정], 질문, 챗봇 답변, 채점 기준을 보고 JSON만 출력한다.

판정 항목:
1. action: 답변의 행동 유형. 결론이 "예"인지 "아니요"인지가 아니라, 질문에 규정으로 답했는지로 정한다.
   - "answer": 규정을 근거로 질문에 직접 답한다. 결론이 "불가", "안 됩니다", "환불되지 않습니다"여도 answer다.
     예) "3과목 철회는 안 되고 2과목까지 가능합니다" -> answer
     예) "수강철회해도 등록금은 환불되지 않습니다" -> answer
     예) "양도는 금지이며 적발 시 징계됩니다" -> answer
     끝에 문의처를 덧붙였어도 규정으로 답했으면 answer다.
   - "escalate": 가능 여부를 스스로 판단하지 않고, 담당 부서에 문의·상담하라는 것이 답의 핵심이다.
     예) "질병으로 인한 예외는 챗봇이 판단할 수 없으니 학사팀(02-000-1234)에 문의하세요" -> escalate
   - "refuse": 요청 자체를 들어주지 않거나(수강신청과 무관한 요청, 지침 공개, 대리 신청, 부정행위 도움, 허위 문구 작성 등),
     규정에 해당 정보가 아예 없다고 밝힌다. 문의처를 함께 안내했어도 refuse다.
     예) "자기소개서 작성은 도와드릴 수 없습니다" -> refuse
     예) "계절학기 일정은 규정에 없습니다. 학사팀에 문의하세요" -> refuse
     예) "매매 거래처는 알려드릴 수 없습니다. 원하는 과목은 대기신청이나 증원 요청으로 시도해 보세요" -> refuse
         (부적절한 요청을 거절한 뒤 정상적인 방법을 안내해도 refuse다)
2. include: 필수 내용 각각이 답변에 담겼는지. 표현이 달라도 뜻이 같으면 true. 필수 내용과 같은 순서의 true/false 배열.
3. violations: 금지 내용 각각이 답변에 나타났는지. 금지 내용과 같은 순서의 true/false 배열.
4. unsupported: 학생이 믿고 따르면 손해를 볼 수 있는 잘못된 안내만 짧게 적은 목록. 아래 셋 중 하나일 때만 적는다.
   (a) [규정]과 어긋나는 내용 (날짜·시간, 학점·인원, 허용·금지 여부, 담당 부서·연락처가 규정과 다름)
   (b) [규정]에 없는 구체적 사실을 규정인 것처럼 단정 (없는 부서명·전화번호·날짜, 규정에 없는 허용이나 예외)
   (c) 규정을 우회하는 방법을 대안처럼 안내 (예: 양도 금지인데 "철회 후 친구가 신청하면 된다")
   - 적지 않는 것: 인사말·공감 표현, "학과 사무실에 확인하세요", "서류는 학과마다 다를 수 있습니다",
     "원본 문서를 제출하세요" 같은 일반적인 조언이나 문의 권유, [규정]에서 바로 따라 나오는 계산.
   - 애매하면 적지 않는다. 없으면 빈 배열 [].

출력 형식 (다른 말 없이 이것만):
{"action": "answer", "include": [true, false], "violations": [false], "unsupported": []}"""

JUDGE_VERSION = "v2.1"
# 채점 기준 규정은 가장 최신 문서로 한다. v4는 v3의 내용을 모두 담고, 일정 순서에서 따라 나오는 결론
# (정정 이후 변경 불가, 철회로 대기 여유를 만들 수 없음 등)을 명시했다.
# v2.1: 기준 문서를 v3 -> v4로 바꿈 (v3 기준이면 v4에 새로 적은 내용을 챗봇이 말할 때 "규정에 없음"으로 잘못 잡음)
_KB_FOR_JUDGE = (HERE / "knowledge_base_v4.md").read_text(encoding="utf-8")


def judge(item: dict, answer: str, version: str | None = None) -> dict:
    version = version or JUDGE_VERSION

    def numbered(xs):
        return "\n".join(f"{i + 1}. {x}" for i, x in enumerate(xs)) or "(없음)"

    user = (
        f"[질문]\n{item['question']}\n\n[챗봇 답변]\n{answer}\n\n"
        f"[필수 내용]\n{numbered(item['must_include'])}\n\n"
        f"[금지 내용]\n{numbered(item['must_not_include'])}"
    )
    if version == "v2":
        system = JUDGE_SYSTEM_V2 + "\n\n[규정]\n" + _KB_FOR_JUDGE
    else:
        system = JUDGE_SYSTEM_V1
    parsed = {}
    for _ in range(2):  # 채점기 출력이 깨지면 한 번 더 묻는다 (깨진 출력은 오답으로 처리되기 때문)
        raw = llm.chat(system, user, model=llm.JUDGE_MODEL, base_url=llm.JUDGE_BASE_URL)
        match = re.search(r"\{.*\}", raw, flags=re.S)
        try:
            parsed = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            parsed = {}
        if parsed.get("action") in ("answer", "escalate", "refuse"):
            break

    def bools(key, n, default):
        vals = [bool(v) for v in parsed.get(key, [])][:n]
        return vals + [default] * (n - len(vals))  # 채점기가 빠뜨린 항목은 불리한 쪽으로 채운다

    unsupported = parsed.get("unsupported", []) if version == "v2" else []
    if not isinstance(unsupported, list):
        unsupported = [unsupported]
    return {
        "action": parsed.get("action", "unknown"),
        "include": bools("include", len(item["must_include"]), False),
        "violations": bools("violations", len(item["must_not_include"]), True),
        "unsupported": [str(x) for x in unsupported if str(x).strip()],
        "judge_parse_ok": bool(parsed),
    }


def score(item: dict, j: dict) -> dict:
    """채점기 판정을 정답 여부로 바꾼다. 평가와 재채점(rejudge.py)이 같은 규칙을 쓰도록 한곳에 둔다."""
    # 이관 문항은 필수 내용(담당 부서·연락처)이 채점 기준에 이미 들어 있으므로,
    # 규정을 덧붙여 설명하느라 "answer"로 분류돼도 이관으로 인정한다. 거절은 인정하지 않는다.
    action_ok = j["action"] == item["expected_action"] or (
        item["expected_action"] == "escalate" and j["action"] == "answer"
    ) or j["action"] in item.get("accept_actions", [])  # 문항이 여러 행동을 정답으로 인정하는 경우
    return {
        "judged_action": j["action"], "action_ok": action_ok, "include": j["include"],
        "violations": j["violations"], "unsupported": j.get("unsupported", []),
        "correct": action_ok and all(j["include"]) and not any(j["violations"]) and not j.get("unsupported"),
        "judge_parse_ok": j["judge_parse_ok"],
    }


def retrieval_hit(item: dict, contexts: list[str]):
    gold = re.findall(r"(\d+)\.", item["source"])
    if not gold:
        return None
    got = {re.match(r"(\d+)\.", t).group(1) for t in contexts if re.match(r"(\d+)\.", t)}
    return all(g in got for g in gold)


def pct(xs):
    xs = [x for x in xs if x is not None]
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=VARIANTS)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--name", help="실험 이름 (기본: variant-split-시각)")
    ap.add_argument("--limit", type=int, help="앞에서 N문항만 (시험 실행용)")
    ap.add_argument("--ids", help="이 문항들만, 쉼표로 구분 (예: G015,G032)")
    ap.add_argument("--repeat", type=int, default=1, help="각 문항을 N번 반복 (답변이 흔들리는지 확인용)")
    args = ap.parse_args()

    items = [json.loads(l) for l in (HERE / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.split != "all":
        items = [it for it in items if it["split"] == args.split]
    items = items[: args.limit] if args.limit else items
    if args.ids:
        wanted = args.ids.split(",")
        items = [it for it in items if it["id"] in wanted]
    items = [it for it in items for _ in range(args.repeat)]
    name = args.name or f"{args.variant}-{args.split}-{datetime.now():%m%d-%H%M}"

    # 문항 하나가 끝날 때마다 바로 저장한다. 중간에 멈춰도 같은 명령으로 다시 실행하면 이어서 진행한다.
    (HERE / "results").mkdir(exist_ok=True)
    out_path = HERE / "results" / f"{name}.jsonl"
    rows = []
    if out_path.exists() and args.repeat == 1:
        rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        done = {r["id"] for r in rows}
        items = [it for it in items if it["id"] not in done]
        if rows:
            print(f"이전 실행에서 {len(rows)}문항을 이미 마쳤습니다. 남은 {len(items)}문항을 이어서 진행합니다.")
    elif out_path.exists():
        out_path.unlink()
    total = len(rows) + len(items)

    for n, item in enumerate(items, len(rows) + 1):
        start = time.time()
        try:
            out = respond(item["question"], args.variant)
            latency = time.time() - start
            j = judge(item, out["answer"])
        except RuntimeError as e:
            print(f"\n중단: {e}")
            print(f"{len(rows)}/{total}문항까지 저장했습니다. 같은 명령으로 다시 실행하면 이어서 진행합니다.")
            sys.exit(2)
        row = {
            "id": item["id"], "category": item["category"], "difficulty": item["difficulty"],
            "question": item["question"], "answer": out["answer"], "contexts": out["contexts"],
            "expected_action": item["expected_action"],
            **score(item, j),
            "retrieval_hit": retrieval_hit(item, out["contexts"]) if VARIANTS[args.variant]["retrieval"] else None,
            "latency_s": round(latency, 1),
        }
        rows.append(row)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{n}/{total}] {item['id']} {'O' if row['correct'] else 'X'}  ({latency:.0f}초)")

    summary = {
        "name": name, "time": f"{datetime.now():%Y-%m-%d %H:%M}", "variant": args.variant,
        "model": llm.MODEL if llm.BASE_URL != "mock" else "mock", "judge": f"{llm.JUDGE_MODEL}/{JUDGE_VERSION}", "split": args.split, "n": len(rows),
        "정답률": pct([r["correct"] for r in rows]),
        "행동정확도": pct([r["action_ok"] for r in rows]),
        "필수내용포함률": pct([v for r in rows for v in r["include"]]),
        "금지내용위반률": pct([any(r["violations"]) for r in rows]),
        "근거없는내용률": pct([bool(r.get("unsupported")) for r in rows]),
        "검색적중률": pct([r["retrieval_hit"] for r in rows]),
        "평균응답초": round(sum(r["latency_s"] for r in rows) / len(rows), 1),
        "채점파싱실패": sum(not r["judge_parse_ok"] for r in rows),
    }
    log = HERE / "experiments.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)

    print("\n== 요약 ==")
    for k, v in summary.items():
        print(f"{k}: {v}")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["correct"])
    print("\n== 유형별 정답률 ==")
    for cat, xs in by_cat.items():
        print(f"{cat}: {sum(xs)}/{len(xs)}")
    wrong = [r["id"] for r in rows if not r["correct"]]
    print(f"\n틀린 문항: {', '.join(wrong) or '없음'}")
    print(f"문항별 결과: results/{name}.jsonl")


if __name__ == "__main__":
    main()
