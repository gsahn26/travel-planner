"""여행 일정 플래너 - 3단계: 워커가 카카오 장소 검색 도구로 실제 장소 일정 작성

바뀐 점 (2단계 대비)
  - worker 가 LLM 에이전트(create_agent)가 되어 search_places 도구를 스스로 호출한다. (수업 5장)
  - 도구는 카카오 로컬 API(키워드로 장소 검색)를 부른다. -> 실제 존재하는 장소만 일정에 쓰게 한다.

준비: 맥 터미널에서 키 두 개를 환경변수로 설정 (채팅에 붙여넣지 마세요)
    export OPENAI_API_KEY=...
    export KAKAO_REST_API_KEY=...     # 카카오 개발자 > 내 앱 > 앱 키 > 'REST API 키'
"""
import getpass
import operator
import os
from typing import Annotated, TypedDict

import requests
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

for name, label in (("OPENAI_API_KEY", "OpenAI API 키"), ("KAKAO_REST_API_KEY", "카카오 REST API 키")):
    if not os.environ.get(name):
        os.environ[name] = getpass.getpass(f"{label} 입력(화면에 안 보임): ")

MODEL = "gpt-4o-mini"


# ---------- State ----------
class State(TypedDict):
    city: str
    days: int
    themes: list[str]
    plans: Annotated[list[str], operator.add]
    result: str


class WorkerState(TypedDict):
    city: str
    day: int
    theme: str


class Plan(BaseModel):
    themes: list[str] = Field(
        description="날짜별 여행 테마. 1일차부터 순서대로, 서로 겹치지 않게. "
                    "각 항목은 20자 이내의 짧은 문구 (예: '해운대와 광안리 바다 산책')"
    )


def get_llm():
    return ChatOpenAI(model=MODEL, temperature=0.7)


# ---------- 도구: 카카오 장소 검색 ----------
@tool
def search_places(query: str) -> str:
    """카카오 지도에서 장소를 키워드로 검색한다.
    query 예: '부산 해운대 맛집', '제주 애월 카페', '서울 경복궁'.
    지역명을 반드시 포함할 것. 반환: 장소 이름, 분류, 주소, 지도 링크 최대 5개.
    일정에 넣을 장소는 반드시 이 도구로 확인한 것만 사용한다."""
    try:
        r = requests.get(
            "https://dapi.kakao.com/v2/local/search/keyword.json",
            headers={"Authorization": f"KakaoAK {os.environ['KAKAO_REST_API_KEY']}"},
            params={"query": query, "size": 5},
            timeout=10,
        )
        r.raise_for_status()
    except Exception as e:  # 도구가 실패해도 그래프 전체가 죽지 않게 문자열로 알려 준다
        return f"검색 실패: {e}"

    docs = r.json().get("documents", [])
    if not docs:
        return "검색 결과가 없습니다. 다른 키워드로 다시 검색해 보세요."
    return "\n".join(
        f"- {d['place_name']} | {d['category_name']} | {d['road_address_name'] or d['address_name']} | {d['place_url']}"
        for d in docs
    )


WORKER_PROMPT = (
    "당신은 여행 일정 작성자입니다. 주어진 도시와 테마로 하루 일정을 오전/점심/오후/저녁으로 나눠 씁니다.\n"
    "규칙:\n"
    "1) 장소는 반드시 search_places 도구로 검색해서 나온 곳만 사용합니다. 검색 결과에 없는 장소를 지어내지 않습니다.\n"
    "2) 도구는 2~4번만 호출합니다. (예: 오전 명소, 점심 식당, 저녁 식당)\n"
    "3) 각 시간대마다 '장소 이름 - 한 줄 설명 (주소)' 형식으로 씁니다.\n"
    "4) 이동이 길어지지 않게 가까운 곳끼리 묶습니다."
)

_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = create_agent(get_llm(), tools=[search_places], system_prompt=WORKER_PROMPT)
    return _agent


# ---------- 노드 ----------
def orchestrator(state: State) -> dict:
    planner = get_llm().with_structured_output(Plan)
    prompt = (
        f"{state['city']} {state['days']}일 여행의 날짜별 테마를 정확히 {state['days']}개 만들어 주세요. "
        "이동 동선이 자연스럽도록 가까운 지역끼리 묶고, 테마가 서로 겹치지 않게 해 주세요."
    )
    themes = planner.invoke(prompt).themes
    if len(themes) < state["days"]:
        raise ValueError(f"테마가 {len(themes)}개뿐입니다 (필요: {state['days']}개). 다시 실행해 보세요.")
    themes = themes[: state["days"]]
    print(f"[orchestrator] {state['days']}일 -> 테마 {len(themes)}개")
    for i, t in enumerate(themes, start=1):
        print(f"   {i}일차: {t}")
    return {"themes": themes}


def assign_workers(state: State) -> list[Send]:
    return [
        Send("worker", {"city": state["city"], "day": i, "theme": theme})
        for i, theme in enumerate(state["themes"], start=1)
    ]


def worker(state: WorkerState) -> dict:
    print(f"[worker] {state['day']}일차 시작")
    question = f"도시: {state['city']}\n{state['day']}일차 테마: {state['theme']}\n이 테마로 하루 일정을 써 주세요."
    try:
        # recursion_limit: 도구 루프가 끝없이 돌지 않게 상한을 둔다 (수업 10장)
        out = get_agent().invoke({"messages": [("user", question)]}, config={"recursion_limit": 12})
        text = out["messages"][-1].content
    except Exception as e:
        text = f"(일정 작성 실패: {e})"
    return {"plans": [f"{state['day']}일차 ({state['theme']})\n{text}"]}


def combine(state: State) -> dict:
    ordered = sorted(state["plans"], key=lambda p: int(p.split("일차")[0]))
    return {"result": "\n\n".join(ordered)}


# ---------- 그래프 ----------
builder = StateGraph(State)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("combine", combine)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", assign_workers, ["worker"])
builder.add_edge("worker", "combine")
builder.add_edge("combine", END)
graph = builder.compile()


if __name__ == "__main__":
    # 먼저 도구만 단독으로 확인 (카카오 키가 맞는지)
    print("[도구 테스트]")
    print(search_places.invoke({"query": "부산 해운대 맛집"}))

    city, days = "부산", 2
    print(f"\n===== {city} {days}일 =====")
    out = graph.invoke({"city": city, "days": days, "plans": []})
    print("\n" + out["result"])
