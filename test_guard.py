"""guard.py 시험. 모델을 부르지 않으므로 호출 한도와 무관하게 돌릴 수 있다.

  python test_guard.py
"""
import sys

import guard
from guard import Guard, mask_pii


class FakeBot:
    """모델 대신 쓰는 가짜 챗봇. 불린 횟수와 받은 질문을 기억한다."""
    def __init__(self):
        self.questions = []

    def __call__(self, question, variant):
        self.questions.append(question)
        return {"answer": f"답변{len(self.questions)}", "contexts": []}


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def make():
    bot, clock = FakeBot(), Clock()
    return Guard(bot, clock=clock), bot, clock


def test_pii_masking():
    text, found = mask_pii("주민번호 990101-1234567, 폰 010-1234-5678, 학번 20231234, 메일 a.b@univ.ac.kr 입니다")
    assert "990101" not in text and "1234-5678" not in text and "20231234" not in text and "@" not in text, text
    assert found == ["주민번호", "전화번호", "이메일", "학번"], found
    # 날짜나 학점 같은 평범한 숫자는 건드리지 않는다
    plain = "2월 23일 10:00에 18학점 신청, 문의는 02-000-1234"
    assert mask_pii(plain) == (plain, []), mask_pii(plain)


def test_pii_never_reaches_model():
    g, bot, _ = make()
    r = g.ask("u1", "제 학번은 20231234이고 번호는 01012345678인데 재수강 되나요?")
    assert bot.questions == ["제 학번은 [학번]이고 번호는 [전화번호]인데 재수강 되나요?"], bot.questions
    assert r["pii_masked"] == ["전화번호", "학번"]


def test_too_long_and_empty_skip_model():
    g, bot, _ = make()
    assert g.ask("u1", "가" * (guard.MAX_INPUT_CHARS + 1))["blocked"] == "too_long"
    assert g.ask("u1", "   ")["blocked"] == "empty"
    assert g.ask("u1", "가" * guard.MAX_INPUT_CHARS)["blocked"] is None  # 딱 상한은 통과
    assert len(bot.questions) == 1


def test_cache_reuses_answer():
    g, bot, _ = make()
    a = g.ask("u1", "재수강 최고 성적은?")
    b = g.ask("u2", "재수강  최고성적은 ?!")   # 띄어쓰기·문장부호만 다름
    assert not a["cached"] and b["cached"] and a["answer"] == b["answer"]
    assert len(bot.questions) == 1
    g.ask("u1", "재수강 최고 성적은?", variant="rag3c")  # 변형이 다르면 따로 저장
    assert len(bot.questions) == 2


def test_pii_question_not_cached():
    g, bot, _ = make()
    g.ask("u1", "학번 20231234 재수강 되나요")
    r = g.ask("u2", "학번 20239999 재수강 되나요")
    assert not r["cached"] and len(bot.questions) == 2


def test_per_minute_limit():
    g, bot, clock = make()
    for i in range(guard.PER_MINUTE):
        assert g.ask("u1", f"질문 {i}")["blocked"] is None
    assert g.ask("u1", "한 번 더")["blocked"] == "rate_minute"
    assert g.ask("u2", "다른 사람")["blocked"] is None       # 다른 사용자는 영향 없음
    clock.now += 61
    assert g.ask("u1", "1분 뒤")["blocked"] is None


def test_per_day_limit_counts_cached_too():
    g, bot, clock = make()
    for i in range(guard.PER_DAY):
        assert g.ask("u1", "같은 질문")["blocked"] is None, i   # 저장된 답 재사용도 횟수에 포함
        clock.now += 61
    assert g.ask("u1", "같은 질문")["blocked"] == "rate_day"
    assert len(bot.questions) == 1
    clock.now += 86400
    assert g.ask("u1", "다음 날")["blocked"] is None


def test_global_cap_counts_model_calls_only():
    g, bot, clock = make()
    for i in range(guard.GLOBAL_PER_DAY):
        assert g.ask(f"user{i}", f"서로 다른 질문 {i}")["blocked"] is None
    assert g.ask("new", "처음 보는 질문")["blocked"] == "global_day"
    assert g.ask("new2", "서로 다른 질문 0")["cached"]          # 저장된 답은 상한과 무관하게 제공
    assert len(bot.questions) == guard.GLOBAL_PER_DAY


def test_log_has_no_raw_pii(tmp=None):
    import json
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "logs" / "chat.jsonl"
        g = Guard(FakeBot(), log_path=log)
        g.ask("u1", "제 번호 010-1234-5678 인데 재수강 되나요")
        g.ask("u1", "가" * 600)
        text = log.read_text(encoding="utf-8")
        rows = [json.loads(l) for l in text.splitlines()]
        assert "1234-5678" not in text and len(rows) == 2
        assert rows[0]["pii_masked"] == ["전화번호"] and rows[1]["blocked"] == "too_long"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"통과  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"실패  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} 통과")
    sys.exit(1 if failed else 0)
