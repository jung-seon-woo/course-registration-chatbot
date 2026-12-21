"""수강신청 민원 안내 챗봇 웹 화면 (Streamlit).

로컬 실행:  streamlit run app.py
배포(Streamlit Community Cloud): 앱 설정의 Secrets에 아래를 넣는다.
    LLM_API_KEY = "Gemini API 키"
    LLM_MODEL = "모델1,모델2"   # 선택. 넣지 않으면 아래 APP_MODELS
"""
import os
import traceback
import uuid

import streamlit as st


def load_secrets() -> None:
    """Secrets를 환경변수로 옮긴다. 화면이 다시 그려질 때마다 불러서, 실행 중에 Secrets를 바꿔도 반영되게 한다.
    [general] 같은 구역 아래에 넣은 경우도 찾는다."""
    try:
        found = {}
        for k, v in st.secrets.items():
            if isinstance(v, dict) or hasattr(v, "items"):
                found.update({ik: iv for ik, iv in v.items() if ik.upper().startswith("LLM_")})
            elif k.upper().startswith("LLM_"):
                found[k] = v
        for k, v in found.items():
            os.environ[k.upper()] = str(v).strip()
    except FileNotFoundError:
        pass  # 로컬에서 secrets 파일이 없으면 api_key.txt를 쓴다


# 무료 Gemini 모델은 모델마다 하루 한도가 작다(약 20회). 앞 모델의 한도가 끝나면 다음 모델로 넘어간다.
# 순서: 개발용 문항 일부(19개)에서 18개 정답인 모델 -> 재수강 시험 질문에 바르게 답한 빠른 모델들 -> 느린 모델(약 10초).
# gemini-3.5-flash-lite는 재수강 질문에 틀린 답을 내서 넣지 않았다.
APP_MODELS = "gemini-3-flash-preview,gemini-flash-lite-latest,gemini-3.1-flash-lite,gemini-3.5-flash"

load_secrets()
os.environ.setdefault("LLM_MODEL", APP_MODELS)

import chatbot                        # noqa: E402,F401  (설정 확인용으로 먼저 불러 둔다)
from guard import NOTICE, Guard      # noqa: E402

VARIANT = "full-kb4"  # 골든셋 실험으로 채택한 구성
EXAMPLES = [
    "3학년 본 수강신청은 언제인가요?",
    "B0 받은 과목 재수강할 수 있나요?",
    "18학점 꽉 채운 상태에서 대기를 걸어놨어요. 자리 나면 들어가지나요?",
]

def _reason(e: Exception) -> str:
    """운영자가 원인을 알 수 있도록 오류를 짧게 분류한다 (키 값이나 내부 경로는 보여 주지 않는다)."""
    import llm
    text = str(e)
    if llm.api_key() == "none":
        return "API 키가 설정되지 않았습니다 (Secrets에 LLM_API_KEY 필요)"
    import re
    google_msg = re.search(r'"message":\s*"([^"]{0,160})', text)
    detail = f" / Google 응답: {google_msg.group(1)}" if google_msg else ""
    key = llm.api_key()
    if any(c in text for c in ("401", "403", "API key", "API_KEY")):
        # 키 자체는 보여 주지 않고, 잘못 붙여 넣었는지 판단할 수 있는 정보(길이, 따옴표·공백 섞임)만 보여 준다
        odd = [n for n, bad in (("따옴표", any(q in key for q in "\"'“”‘’")), ("공백", any(ch.isspace() for ch in key))) if bad]
        import hashlib
        fp = hashlib.sha256(key.encode()).hexdigest()[:8]  # 키 지문: 키를 드러내지 않고 로컬 키와 같은지 비교하는 용도
        return (f"API 키가 거부되었습니다 (키 길이 {len(key)}자, 시작 '{key[:3]}', 지문 {fp}"
                + (f", 키 안에 {'·'.join(odd)} 섞임" if odd else "") + f"){detail}")
    if "한도" in text or "429" in text:
        return "오늘 무료 사용량이 모두 끝났습니다. 매일 오후 5시(한국 시간)쯤 다시 열립니다"
    if "404" in text:
        return f"모델을 찾을 수 없습니다 ({os.environ.get('LLM_MODEL')})"
    return f"{type(e).__name__}{detail}"


st.set_page_config(page_title="수강신청 안내 챗봇", page_icon="🎓")


@st.cache_resource
def get_guard() -> Guard:
    # 모든 이용자가 하나의 보안 층을 공유한다 (서비스 전체 하루 상한, 답변 재사용이 이용자 사이에 적용되도록)
    # respond를 직접 넘기면, 처음 켜질 때의 모듈(그때의 키·설정)을 계속 붙들고 있게 된다.
    # 매번 현재 불러온 chatbot 모듈의 respond를 찾아 부르도록 한 단계 감싼다.
    def call(question: str, variant: str) -> dict:
        import chatbot
        return chatbot.respond(question, variant)
    return Guard(call)


guard = get_guard()
if "user_id" not in st.session_state:
    st.session_state.user_id = uuid.uuid4().hex
    st.session_state.messages = []

st.title("🎓 수강신청 안내 챗봇")
st.caption("한국대학교 2027학년도 1학기 학부 수강신청 안내 (가상 규정으로 만든 데모)")
st.info(NOTICE)

with st.sidebar:
    st.subheader("이 챗봇은")
    st.markdown(
        "- 실험용으로 만든 **가상의 대학 규정**만 근거로 답합니다. 실제 학교 정보가 아닙니다.\n"
        "- 규정에 없는 내용이나 개인 사정은 판단하지 않고 담당 부서를 안내합니다.\n"
        "- 이용 횟수에 제한이 있습니다 (1분 5회, 하루 50회).\n"
        "- 입력 내용은 Google Gemini API로 전송됩니다. 개인정보를 입력하지 마세요."
    )
    st.subheader("예시 질문")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    if st.button("대화 지우기", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("수강신청에 대해 물어보세요 (500자 이내)")
question = question or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("규정을 확인하는 중..."):
            try:
                result = guard.ask(st.session_state.user_id, question, VARIANT)
                answer = result["answer"]
                if result["pii_masked"]:
                    answer += f"\n\n_입력하신 {', '.join(result['pii_masked'])}은(는) 가린 뒤 처리했습니다._"
            except Exception as e:
                # 원인은 서버 로그(Manage app -> Logs)에 남긴다. 키 값은 오류 문구에 들어 있지 않다.
                traceback.print_exc()
                answer = "지금은 답변을 만들 수 없습니다. 잠시 후 다시 시도하거나 학사팀(02-000-1234)으로 문의해 주세요."
                answer += f"\n\n_원인: {_reason(e)}_"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
