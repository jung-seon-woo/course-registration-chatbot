"""보안·비용 1단계: 모델을 부르기 전에 코드로 막는 층.

순서: 입력 길이 확인 -> 개인정보 가리기 -> 저장된 답 재사용 -> 횟수 제한 -> 챗봇 호출 -> 기록
모델의 판단에 기대지 않고 코드로 막으므로, 프롬프트 공격으로는 우회할 수 없다.
"""
import json
import re
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

MAX_INPUT_CHARS = 500        # 이보다 긴 질문은 받지 않는다
PER_MINUTE = 5               # 사용자 1명이 1분에 보낼 수 있는 질문 수
PER_DAY = 50                 # 사용자 1명이 하루에 보낼 수 있는 질문 수
GLOBAL_PER_DAY = 400         # 서비스 전체의 하루 모델 호출 상한 (무료 한도 500회보다 낮게)
CACHE_MAX = 1000             # 저장해 두는 답의 최대 개수

NOTICE = "개인정보(주민번호, 전화번호, 학번 등)는 입력하지 마세요. 안내 내용의 최종 확인은 학사팀(02-000-1234)에 하시기 바랍니다."
MSG_TOO_LONG = f"질문이 너무 깁니다. {MAX_INPUT_CHARS}자 이내로 줄여서 다시 질문해 주세요."
MSG_EMPTY = "질문을 입력해 주세요."
MSG_RATE_MINUTE = "질문이 너무 빠르게 들어오고 있습니다. 잠시 후 다시 시도해 주세요."
MSG_RATE_DAY = "오늘 이용할 수 있는 질문 횟수를 모두 사용했습니다. 급한 문의는 학사팀(02-000-1234)으로 연락해 주세요."
MSG_GLOBAL = "지금은 이용자가 많아 챗봇 답변이 어렵습니다. 학사팀(02-000-1234)으로 문의해 주세요."

# 가릴 개인정보 패턴. 위에서부터 차례로 적용한다 (긴 패턴 먼저).
PII_PATTERNS = [
    # 한글은 \b 경계로 잡히지 않으므로 "앞뒤가 숫자가 아님"으로 경계를 정한다.
    ("주민번호", re.compile(r"(?<!\d)\d{6}\s*-?\s*[1-4]\d{6}(?!\d)")),
    ("전화번호", re.compile(r"(?<!\d)01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")),
    ("이메일", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("학번", re.compile(r"(?<!\d)(?:19|20)\d{6,8}(?!\d)")),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """개인정보를 [종류]로 바꾼 글과, 찾은 종류 목록을 돌려준다."""
    found = []
    for label, pattern in PII_PATTERNS:
        if pattern.search(text):
            found.append(label)
            text = pattern.sub(f"[{label}]", text)
    return text, found


def _normalize(question: str) -> str:
    """띄어쓰기·문장부호·대소문자만 다른 질문을 같은 질문으로 본다."""
    return re.sub(r"[\s?!.,~]+", "", question.lower())


class Guard:
    def __init__(self, respond_fn, log_path: Path | None = None, clock=time.time):
        self.respond_fn = respond_fn      # (질문, 변형) -> {"answer": ..., "contexts": ...}
        self.log_path = log_path
        self.clock = clock                # 시험할 때 시간을 바꿔 끼울 수 있게 한다
        self.user_calls = defaultdict(deque)   # 사용자별 질문 시각
        self.global_calls = deque()            # 실제 모델 호출 시각
        self.cache = {}

    def _prune(self, calls: deque, window: float):
        now = self.clock()
        while calls and now - calls[0] >= window:
            calls.popleft()

    def ask(self, user_id: str, question: str, variant: str = "full-kb4") -> dict:
        question = question.strip()
        if not question:
            return self._done(user_id, "", MSG_EMPTY, blocked="empty")
        if len(question) > MAX_INPUT_CHARS:
            return self._done(user_id, f"({len(question)}자 입력)", MSG_TOO_LONG, blocked="too_long")

        masked, pii = mask_pii(question)

        # 사용자별 횟수 제한. 저장된 답을 재사용하는 경우에도 센다 (도배 방지).
        calls = self.user_calls[user_id]
        self._prune(calls, 86400)
        if len(calls) >= PER_DAY:
            return self._done(user_id, masked, MSG_RATE_DAY, blocked="rate_day", pii=pii)
        if sum(1 for t in calls if self.clock() - t < 60) >= PER_MINUTE:
            return self._done(user_id, masked, MSG_RATE_MINUTE, blocked="rate_minute", pii=pii)
        calls.append(self.clock())

        # 저장된 답 재사용. 개인정보가 섞인 질문은 저장도 재사용도 하지 않는다.
        key = (variant, _normalize(masked))
        if not pii and key in self.cache:
            return self._done(user_id, masked, self.cache[key], cached=True)

        # 서비스 전체 상한. 모델을 실제로 부르는 경우만 센다.
        self._prune(self.global_calls, 86400)
        if len(self.global_calls) >= GLOBAL_PER_DAY:
            return self._done(user_id, masked, MSG_GLOBAL, blocked="global_day", pii=pii)
        self.global_calls.append(self.clock())

        answer = self.respond_fn(masked, variant)["answer"]
        if not pii and len(self.cache) < CACHE_MAX:
            self.cache[key] = answer
        return self._done(user_id, masked, answer, pii=pii)

    def _done(self, user_id, masked_question, answer, blocked=None, cached=False, pii=()):
        result = {"answer": answer, "blocked": blocked, "cached": cached, "pii_masked": list(pii)}
        if self.log_path:
            # 기록에는 개인정보를 가린 질문만 남긴다. 원문은 어디에도 저장하지 않는다.
            self.log_path.parent.mkdir(exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "user": user_id,
                    "question": masked_question, "blocked": blocked, "cached": cached,
                    "pii_masked": list(pii), "answer_chars": len(answer),
                }, ensure_ascii=False) + "\n")
        return result
