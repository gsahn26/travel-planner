"""여행 일정 플래너 - 1단계: 뼈대 (LLM 없음, API 키 필요 없음)

흐름: START -> orchestrator -> (Send) worker x 일수 -> combine -> END
확인할 것: 기간(days)을 바꾸면 worker가 그 수만큼 실행되는가?
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


class State(TypedDict):
    city: str                                   # 도시
    days: int                                   # 여행 기간(일)
    themes: list[str]                           # 날짜별 테마 (orchestrator가 채움)
    plans: Annotated[list[str], operator.add]   # 워커 결과 모음 (리듀서 필수)
    result: str                                 # 최종 합친 일정


class WorkerState(TypedDict):
    """Send로 워커 하나에게만 전달되는 전용 상태"""
    city: str
    day: int
    theme: str


def orchestrator(state: State) -> dict:
    # 2단계에서 이 부분을 LLM이 테마를 짜도록 바꿉니다.
    themes = [f"테마 {i}" for i in range(1, state["days"] + 1)]
    print(f"[orchestrator] {state['days']}일 -> 테마 {len(themes)}개 생성")
    return {"themes": themes}


def assign_workers(state: State) -> list[Send]:
    # 라우터 역할: 테마 개수만큼 worker를 동적으로 만든다 (오케스트레이터-워커의 핵심)
    return [
        Send("worker", {"city": state["city"], "day": i, "theme": theme})
        for i, theme in enumerate(state["themes"], start=1)
    ]


def worker(state: WorkerState) -> dict:
    # 3단계에서 이 부분을 LLM(+검색 도구)이 하루 일정을 쓰도록 바꿉니다.
    print(f"[worker] {state['day']}일차 실행")
    text = f"{state['day']}일차 ({state['theme']}): {state['city']} 일정 (임시)"
    return {"plans": [text]}


def combine(state: State) -> dict:
    # 워커는 동시에 실행되므로 순서가 섞일 수 있어 일차 순으로 정렬한다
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
    # 그래프 구조 (발표용 그림은 mermaid 텍스트를 mermaid.live 에 붙여넣으면 됨)
    print(graph.get_graph().draw_mermaid())

    for days in (2, 5):
        print(f"\n===== 부산 {days}일 =====")
        out = graph.invoke({"city": "부산", "days": days, "plans": []})
        print(out["result"])
