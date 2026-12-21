"""LLM 호출부. OpenAI 호환 /chat/completions 엔드포인트라면 어디든 붙는다.

환경변수:
  LLM_BASE_URL  기본은 Google AI Studio(Gemini). "mock"이면 LLM 없이 배관만 시험.
  LLM_MODEL     모델 이름
  LLM_API_KEY   없으면 같은 폴더의 api_key.txt를 읽는다

  LLM_BASE_URL=claude-code 이면 이 컴퓨터의 Claude Code(claude -p)를 불러 쓴다.
  구독 계정 사용량에서 차감되며, 실험용으로만 쓴다 (학생 대상 서비스에는 정식 API 키 필요).
  모델 이름은 haiku, sonnet, opus 같은 별칭을 쓴다.
"""
import json
import os
import sys
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from pathlib import Path

_KEY_FILE = Path(__file__).parent / "api_key.txt"

BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
MODEL = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")        # 챗봇 답변용
JUDGE_MODEL = os.environ.get("LLM_JUDGE_MODEL", "gemini-3.8-flash")  # 채점용 (더 강한 모델)
# 채점기만 다른 곳으로 보낼 때 (예: 답변은 Gemini, 채점은 로컬 Claude Code). 없으면 BASE_URL과 같다.
JUDGE_BASE_URL = os.environ.get("LLM_JUDGE_BASE_URL", BASE_URL)
def api_key() -> str:
    """호출할 때마다 키를 읽는다. 웹 앱이 켜진 뒤에 Secrets를 넣어도 바로 반영되도록."""
    key = os.environ.get("LLM_API_KEY", "").strip()
    if not key and _KEY_FILE.exists():
        key = _KEY_FILE.read_text(encoding="utf-8-sig").strip()
    return key or "none"
# 무료 등급의 분당 호출 한도를 넘지 않도록 호출 사이에 두는 최소 간격(초)
MIN_INTERVAL = float(os.environ.get("LLM_MIN_INTERVAL", "2"))
_last_call = 0.0


# Claude Code를 실행할 빈 폴더. 챗봇 폴더에서 실행하면 골든셋 정답 파일에 닿을 수 있으므로 피한다.
_CC_WORKDIR = Path(tempfile.gettempdir()) / "chatbot-claude-code-relay"


def _chat_claude_code(system: str, user: str, model: str) -> str:
    """claude -p 로 질문 하나를 보내고 답을 받는다. 도구·플러그인·MCP·설정 파일을 모두 끄고,
    대화 기록도 남기지 않으므로 매 호출이 서로 독립적이다."""
    _CC_WORKDIR.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", dir=_CC_WORKDIR) as f:
        f.write(system)
        prompt_file = f.name
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config",
           "--no-session-persistence", "--setting-sources", "", "--output-format", "json",
           "--system-prompt-file", prompt_file]
    last_error = None
    try:
        for attempt in range(3):
            try:
                p = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                                   cwd=_CC_WORKDIR, timeout=180)
            except subprocess.TimeoutExpired:
                last_error = RuntimeError(f"Claude Code 응답 시간 초과 (180초, 모델 {model})")
                continue
            try:
                data = json.loads(p.stdout)
            except json.JSONDecodeError:
                last_error = RuntimeError(f"Claude Code 실행 실패: {(p.stderr or p.stdout)[:300]}")
                time.sleep(5 * (attempt + 1))
                continue
            text = str(data.get("result") or "")
            if data.get("is_error"):
                if "limit" in text.lower():
                    # 구독 사용량 한도는 재시도해도 풀리지 않으므로 바로 멈춘다
                    raise RuntimeError(f"Claude 구독 사용량 한도에 걸렸습니다: {text[:200]}")
                last_error = RuntimeError(f"Claude Code 오류: {text[:300]}")
                time.sleep(5 * (attempt + 1))
                continue
            return text.strip()
        raise last_error
    finally:
        os.unlink(prompt_file)


def chat(system: str, user: str, temperature: float = 0.0, model: str | None = None,
         max_tokens: int | None = None, base_url: str | None = None) -> str:
    """model에 쉼표로 여러 모델을 적으면 앞에서부터 쓰고, 하루 한도가 끝났거나 없는 모델이면 다음 모델로 넘어간다."""
    models = [m.strip() for m in (model or os.environ.get("LLM_MODEL", MODEL)).split(",") if m.strip()]
    for i, m in enumerate(models):
        try:
            return _chat_one(system, user, temperature, m, max_tokens, base_url)
        except RuntimeError as e:
            last = i == len(models) - 1
            if last or not ("하루 호출 한도" in str(e) or "HTTP 404" in str(e)):
                raise
            print(f"[llm] {m} 사용 불가 -> {models[i + 1]}로 전환: {str(e)[:80]}", file=sys.stderr)


def _chat_one(system: str, user: str, temperature: float, model: str,
              max_tokens: int | None, base_url: str | None) -> str:
    base = base_url or BASE_URL
    if base == "claude-code":
        # claude -p 에는 온도·답변 길이 옵션이 없다. 답변 길이는 시스템 프롬프트의 "3~5문장" 규칙에 맡긴다.
        return _chat_claude_code(system, user, model or MODEL)
    if base == "mock":
        if "채점" in system:
            return '{"action": "answer", "include": [], "violations": []}'
        return "(모의 답변) 실제 LLM이 연결되지 않았습니다."

    payload = {
        "model": model or MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens  # 답변 길이 상한 (비용 통제)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key()}"},
    )
    last_error = None
    global _last_call
    for attempt in range(8):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            last_error = RuntimeError(f"LLM 호출 실패 (HTTP {e.code}): {detail}")
            if e.code != 429 and e.code < 500:
                raise last_error
            if e.code == 429 and "per day" in detail:
                # 하루 한도는 기다려도 풀리지 않으므로 재시도하지 않고 바로 알린다
                raise RuntimeError(f"하루 호출 한도를 모두 사용했습니다 (모델 {model or MODEL}). 한도가 풀린 뒤 다시 실행하세요.")
        except TimeoutError:
            # 응답이 60초 넘게 없으면 끊고 다시 시도한다 (한 번의 먹통 연결이 전체 실행을 세우지 않게)
            last_error = RuntimeError(f"LLM 응답 시간 초과 (60초, 모델 {model or MODEL})")
        except urllib.error.URLError as e:
            last_error = RuntimeError(
                f"LLM 서버에 연결할 수 없습니다 ({BASE_URL}): {e.reason}. "
                "서버가 켜져 있는지, LLM_BASE_URL이 맞는지 확인하세요."
            )
        # 호출 한도(429)는 길게, 일시적 혼잡(503 등)은 짧게 쉬고 다시 시도한다
        busy = "HTTP 429" in str(last_error)
        time.sleep((20 if busy else 4) * (attempt + 1))
    raise last_error
