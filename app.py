import datetime as dt
import random
from pathlib import Path

import streamlit as st

from dart_rag import answer_question, build_index, format_date


DOWNLOADS_DIR = Path("downloads")


st.set_page_config(
    page_title="DART RAG 기업 분석 챗봇",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_market_data() -> dict[str, list[float]]:
    dates = [dt.date(2026, 1, 1) + dt.timedelta(days=day) for day in range(146)]
    random.seed(42)
    series = {
        "KOSPI": walk(2500, 15, len(dates)),
        "NASDAQ": walk(16000, 100, len(dates)),
        "KODEX 200": walk(33000, 200, len(dates)),
        "WTI 유가": walk(75, 0.8, len(dates)),
        "SK하이닉스": walk(124000, 1800, len(dates)),
        "삼성전자": walk(72000, 800, len(dates)),
    }
    series["date"] = [date.isoformat() for date in dates]
    return series


@st.cache_resource(show_spinner="DART 공시 파일을 읽고 검색 인덱스를 만드는 중입니다.")
def get_rag_index(downloads_dir: str):
    return build_index(downloads_dir)


def walk(start: float, volatility: float, count: int) -> list[float]:
    value = start
    values = []
    for _ in range(count):
        value += random.uniform(-volatility, volatility)
        values.append(round(value, 2))
    return values


def render_source(result, index: int) -> None:
    chunk = result.chunk
    with st.expander(
        f"{index}. {chunk.report_name} | {format_date(chunk.rcept_dt)} | score {result.score:.3f}"
    ):
        st.caption(f"파일: {chunk.source} / 접수번호: {chunk.rcept_no}")
        st.write(chunk.text[:2200])


df_data = get_market_data()
rag_index = get_rag_index(str(DOWNLOADS_DIR))
available_reports = sorted({chunk.report_name for chunk in rag_index.chunks})
available_companies = sorted({chunk.company for chunk in rag_index.chunks if chunk.company})


st.title("DART RAG 기업 분석 챗봇")
st.info(
    "다운로드된 DART 원문 ZIP 파일을 로컬에서 파싱해 검색합니다. "
    "OPENAI_API_KEY가 설정되어 있으면 검색 근거를 바탕으로 생성형 답변을 만들고, "
    "없으면 관련 공시 문단을 추출해 보여줍니다."
)


with st.sidebar:
    st.header("분석 설정")
    target_company = st.selectbox(
        "관심 기업",
        available_companies or ["SK하이닉스"],
        index=0,
    )
    st.metric("인덱싱된 문단", f"{len(rag_index.chunks):,}개")
    st.caption(f"공시 파일: {len(available_reports)}건")

    with st.expander("사용 가능한 공시"):
        for report_name in available_reports:
            st.write(report_name)


metric_cols = st.columns(4)
metric_cols[0].metric("KOSPI", "2,652.10", "+12.45")
metric_cols[1].metric("NASDAQ", "16,325.80", "-45.20")
metric_cols[2].metric("SK하이닉스", "124,220", "+1,700")
metric_cols[3].metric("WTI 유가", "$78.40", "+$1.15")

left, right = st.columns([1.1, 1])

with left:
    st.subheader(f"{target_company} DART RAG 챗봇")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    f"{target_company} 공시 기준으로 답변합니다. "
                    "예: 2026년 1분기 사업연도는 언제까지야? 자기주식 처분 수량과 금액은?"
                ),
            }
        ]

    for message in st.session_state.messages:
        st.chat_message(message["role"]).write(message["content"])

    user_input = st.chat_input("DART 공시에 대해 질문하세요.")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        with st.spinner("관련 공시 문단 검색 중..."):
            results = rag_index.search(user_input, top_k=5)
            answer = answer_question(user_input, results)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").write(answer)

        if results:
            st.subheader("검색 근거")
            for idx, result in enumerate(results, start=1):
                render_source(result, idx)

with right:
    st.subheader("시장 지표")
    selected_metric = st.selectbox(
        "확인할 지표",
        ["SK하이닉스", "KOSPI", "NASDAQ", "KODEX 200", "WTI 유가"],
    )
    chart_data = {
        "date": df_data["date"],
        selected_metric: df_data[selected_metric],
    }
    st.line_chart(chart_data, x="date", y=selected_metric, height=320)

    st.subheader("추천 질문")
    example_questions = [
        "분기보고서의 사업연도 기간은?",
        "회사명, 대표이사, 본점 소재지는?",
        "자기주식 처분 예정 주식 수와 처분 가격은?",
        "자기주식 처분 예정 금액은 얼마야?",
    ]
    for question in example_questions:
        if st.button(question, use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": question})
            results = rag_index.search(question, top_k=5)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer_question(question, results)}
            )
            st.rerun()
