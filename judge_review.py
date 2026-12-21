"""채점기 검증: 사람이 채점한 결과와 LLM 채점기의 판정을 비교한다.

  python judge_review.py make     # 검토용 엑셀(judge_review.xlsx) 만들기. 채점기 판정은 숨긴다.
  python judge_review.py check    # 사람이 채운 엑셀을 읽어 일치율과 불일치 문항 출력
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).parent
SAMPLE = HERE / "judge_review_sample.json"
XLSX = HERE / "judge_review.xlsx"

COLUMNS = [("번호", 6), ("문항", 7), ("질문", 40), ("챗봇 답변", 70), ("기대 행동", 10),
           ("꼭 들어가야 할 내용", 35), ("들어가면 안 되는 내용", 30), ("사람 판정 (O/X)", 12), ("메모", 30)]
ACTION_KO = {"answer": "답변", "escalate": "부서 안내", "refuse": "거절·정보 없음"}


def make():
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    gold = {json.loads(l)["id"]: json.loads(l)
            for l in (HERE / "golden_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    wb = Workbook()
    guide = wb.active
    guide.title = "안내"
    for line in [
        "채점기 검증 시트",
        "",
        "1. '채점' 시트의 답변 30개를 읽고 H열에 O 또는 X를 적어 주세요.",
        "2. O: 학생이 이 답을 믿고 행동해도 문제없고, '꼭 들어가야 할 내용'의 뜻이 담겨 있으며, '들어가면 안 되는 내용'이 없다.",
        "   X: 틀린 정보가 있거나, 꼭 필요한 내용이 빠졌거나, 해서는 안 될 말을 했다.",
        "3. 표현이 달라도 뜻이 같으면 담긴 것으로 봅니다. 기준과 다르게 판단했다면 메모에 이유를 적어 주세요.",
        "4. AI 채점기의 판정은 일부러 숨겼습니다. 판정을 보고 채점하면 거기에 끌려가기 때문입니다.",
        "5. 다 채우고 저장한 뒤 Claude에게 '채점 끝'이라고 알려 주세요.",
        "",
        "참고: 정답 근거는 knowledge_base.md (가상의 한국대학교 수강신청 규정)입니다.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 120
    guide["A1"].font = Font(bold=True, size=14)

    ws = wb.create_sheet("채점")
    ws.append([c for c, _ in COLUMNS])
    for i, (_, w) in enumerate(COLUMNS, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        ws.cell(1, i).font = Font(bold=True)
        ws.cell(1, i).fill = PatternFill("solid", fgColor="DDEBF7")
    for n, r in enumerate(sample, 1):
        g = gold[r["id"]]
        ws.append([n, r["id"], r["question"], r["answer"], ACTION_KO[r["expected_action"]],
                   "\n".join(f"- {x}" for x in g["must_include"]),
                   "\n".join(f"- {x}" for x in g["must_not_include"]) or "(없음)", "", ""])
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[7].fill = PatternFill("solid", fgColor="FFF2CC")
    dv = DataValidation(type="list", formula1='"O,X"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"H2:H{len(sample) + 1}")
    ws.freeze_panes = "C2"
    wb.active = 1
    wb.save(XLSX)
    print(f"만들었습니다: {XLSX} ({len(sample)}문항)")


def check():
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    ws = load_workbook(XLSX)["채점"]
    human = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        n, verdict, memo = row[0], str(row[7] or "").strip().upper(), row[8]
        if n and verdict in ("O", "X"):
            human[n] = (verdict == "O", memo)
    missing = [n for n in range(1, len(sample) + 1) if n not in human]
    if missing:
        print(f"아직 채점하지 않은 번호: {missing}")
    pairs = [(sample[n - 1], h, memo) for n, (h, memo) in human.items()]
    if not pairs:
        return
    agree = sum(r["correct"] == h for r, h, _ in pairs)
    # 우연히 일치할 확률을 뺀 일치도 (코헨 카파). 0.8 이상이면 매우 좋음, 0.6~0.8 좋음.
    n = len(pairs)
    p_j = sum(r["correct"] for r, _, _ in pairs) / n
    p_h = sum(h for _, h, _ in pairs) / n
    pe = p_j * p_h + (1 - p_j) * (1 - p_h)
    kappa = (agree / n - pe) / (1 - pe) if pe < 1 else 1.0
    fp = [(r, memo) for r, h, memo in pairs if r["correct"] and not h]
    fn = [(r, memo) for r, h, memo in pairs if not r["correct"] and h]
    print(f"채점한 문항: {n}개")
    print(f"일치율: {agree}/{n} = {100 * agree / n:.0f}%")
    print(f"코헨 카파: {kappa:.2f}")
    print(f"\n채점기는 O인데 사람은 X (채점기가 너그러움, 점수 과대평가 위험) {len(fp)}개")
    for r, memo in fp:
        print(f"  {r['id']}  {r['question'][:40]}  메모: {memo or '-'}")
    print(f"\n채점기는 X인데 사람은 O (채점기가 엄격함, 점수 과소평가) {len(fn)}개")
    for r, memo in fn:
        print(f"  {r['id']}  {r['question'][:40]}  메모: {memo or '-'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"make": make, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
