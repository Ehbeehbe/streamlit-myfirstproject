import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 모델명은 여기서만 바꾸면 됩니다.
MODEL = "gpt-5.4-nano"

st.title("나의 AI 챗봇")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error(".env 파일에서 OPENAI_API_KEY를 찾을 수 없습니다. 키를 설정한 뒤 다시 실행해주세요.")
    st.stop()

client = OpenAI(api_key=api_key)

# 사이드바: 웹검색 사용 여부
use_web_search = st.sidebar.checkbox("웹검색 사용하기")

if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 내용을 화면에 다시 그려서 계속 남아 있게 한다.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


def answer_with_chat(messages):
    """기존 챗봇 방식: Chat Completions API."""
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content


def answer_with_web_search(messages):
    """웹검색 방식: Responses API의 web_search 도구 사용. (답변, 출처목록) 반환."""
    response = client.responses.create(
        model=MODEL,
        tools=[{"type": "web_search"}],
        input=messages,
    )

    # 응답 본문에서 url_citation 형태의 출처를 모은다.
    citations = []
    for item in response.output:
        if getattr(item, "type", None) != "message":
            continue
        for content in item.content:
            for ann in getattr(content, "annotations", None) or []:
                if getattr(ann, "type", None) == "url_citation":
                    citations.append((ann.title, ann.url))

    return response.output_text, citations


if question := st.chat_input("질문을 입력하세요"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            if use_web_search:
                with st.spinner("웹을 검색하는 중..."):
                    answer, citations = answer_with_web_search(st.session_state.messages)
                if citations:
                    # 중복 링크 제거 후 출처를 답변 아래에 덧붙인다.
                    seen = set()
                    lines = []
                    for title, url in citations:
                        if url in seen:
                            continue
                        seen.add(url)
                        lines.append(f"- [{title or url}]({url})")
                    answer = answer + "\n\n**참고한 출처**\n" + "\n".join(lines)
            else:
                with st.spinner("답변을 생성하는 중..."):
                    answer = answer_with_chat(st.session_state.messages)

            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.error("답변을 생성하는 중 문제가 발생했습니다. 잠시 후 다시 시도해주세요.")
            st.caption(f"오류 상세: {e}")
