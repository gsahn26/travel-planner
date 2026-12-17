"""여행 일정 플래너 - 2단계: 오케스트레이터에 LLM 연결

바뀐 점 (1단계 대비)
  - orchestrator 가 "테마 1, 테마 2" 대신 LLM이 짠 날짜별 테마를 State에 넣는다.
  - 답의 형식은 구조화 출력(with_structured_output)으로 고정한다. (수업 7장, 9장)
  - worker 는 아직 임시 문자열 (3단계에서 LLM으로 바꿈)

준비: 맥 터미널에서 키를 환경변수로 설정 (채팅에 붙여넣지 마세요)
    export OPENAI_API_KEY=여기에_키
"""
import getpass
import operator
import os
from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API 키 입력(화면에 안 보임): ")

MODEL = "gpt-4o-mini"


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
    """LLM이 돌려줄 여행 계획의 형식"""
    themes: list[str] = Field(
        description="날짜별 여행 테마. 1일차부터 순서대로, 서로 겹치지 않게. "
                    "각 항목은 20자 이내의 짧은 문구 (예: '해운대와 광안리 바다 산책')"
    )


def get_llm():
    return ChatOpenAI(model=MODEL, temperature=0.7)


def orchestrator(state: State) -> dict:
    planner = get_llm().with_structured_output(Plan)
    prompt = (
        f"{state['city']} {state['days']}일 여행의 날짜별 테마를 정확히 {state['days']}개 만들어 주세요. "
        "이동 동선이 자연스럽도록 가까운 지역끼리 묶고, 테마가 서로 겹치지 않게 해 주세요."
    )
    plan = planner.invoke(prompt)

    themes = plan.themes
    # LLM이 개수를 틀릴 수 있으므로 코드로 한 번 더 확인한다 (게이트의 아이디어)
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
    # 3단계에서 LLM(+검색 도구)으로 바꿉니다.
    print(f"[worker] {state['day']}일차 실행")
    return {"plans": [f"{state['day']}일차 ({state['theme']}): 일정 작성 예정"]}


def combine(state: State) -> dict:
    ordered = sorted(state["plans"], key=lambda p: int(p.split("일차")[0]))
    return {"result": "\n".join(ordered)}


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
    for city, days in (("부산", 2), ("제주", 4)):
        print(f"\n===== {city} {days}일 =====")
        out = graph.invoke({"city": city, "days": days, "plans": []})
        print(out["result"])
