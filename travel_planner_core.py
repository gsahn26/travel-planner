"""여행 일정 플래너 - 핵심 로직 (앱에서 불러다 씀)

step3.py 와 같은 구조(오케스트레이터 -> 워커 x 일수 -> 합치기)이고, 달라진 점은 두 가지입니다.
  1) 워커의 답을 '글'이 아니라 구조화된 데이터(시간대, 장소 이름, 설명)로 받는다.
  2) 카카오 검색 결과의 좌표(위도, 경도)를 기억해 두었다가, 일정에 쓴 장소와 이름으로 짝지어 지도에 쓴다.
"""
import math
import operator
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal, TypedDict

import requests
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

MODEL = "gpt-4o-mini"

# 카카오 검색에서 나온 장소 정보(좌표 포함). 워커가 동시에 쓰므로 lock 사용
PLACE_CACHE: dict[str, dict] = {}
_LOCK = threading.Lock()


# ---------- 데이터 형식 ----------
class Slot(BaseModel):
    # Literal로 엄격하게 막으면 모델이 '아침'처럼 쓸 때 형식 검사에서 거절당해 같은 단계를 반복하다 상한에 걸린다.
    # 그래서 문자열로 받고, 아래 normalize_time()에서 코드로 정리한다.
    time: str = Field(description="시간대. 반드시 '오전', '점심', '오후', '저녁' 중 하나")
    place_name: str = Field(description="search_places 결과에 나온 장소 이름을 글자 그대로 (바꾸거나 줄이지 말 것)")
    description: str = Field(description="이 장소에서 할 일 한 줄 설명")


class DayPlan(BaseModel):
    slots: list[Slot] = Field(description="하루 일정. 오전, 점심, 오후, 저녁 순서로 3~4개")


class Plan(BaseModel):
    themes: list[str] = Field(
        description="날짜별 여행 테마. 1일차부터 순서대로, 서로 겹치지 않게. "
                    "각 항목은 20자 이내의 짧은 문구 (예: '해운대와 광안리 바다 산책'). "
                    "'1일차' 같은 날짜 표시는 붙이지 말 것"
    )


class State(TypedDict):
    city: str
    days: int
    themes: list[str]
    plans: Annotated[list[dict], operator.add]   # 워커 결과 모음 (리듀서 필수)
    result: list[dict]                            # 일차 순서로 정렬된 최종 일정


class WorkerState(TypedDict):
    city: str
    day: int
    theme: str
    other_themes: list[str]   # 다른 날 테마 (워커끼리는 서로의 결과를 못 보므로 테마라도 알려 준다)


def get_llm():
    return ChatOpenAI(model=MODEL, temperature=0.7)


# ---------- 도구: 카카오 장소 검색 ----------
@tool
def search_places(query: str) -> str:
    """카카오 지도에서 장소를 키워드로 검색한다.
    query 예: '부산 해운대 맛집', '제주 애월 카페', '서울 경복궁'.
    지역명을 반드시 포함할 것. 반환: 장소 이름, 분류, 주소, 지도 링크 최대 5개.
    일정에 넣을 장소는 반드시 이 도구로 확인한 것만 사용하고, 이름은 결과에 나온 그대로 쓴다."""
    try:
        r = requests.get(
            "https://dapi.kakao.com/v2/local/search/keyword.json",
            headers={"Authorization": f"KakaoAK {os.environ['KAKAO_REST_API_KEY']}"},
            params={"query": query, "size": 5},
            timeout=10,
        )
        r.raise_for_status()
    except Exception as e:
        return f"검색 실패: {e}"

    docs = r.json().get("documents", [])
    if not docs:
        return "검색 결과가 없습니다. 다른 키워드로 다시 검색해 보세요."
    lines = []
    with _LOCK:
        for d in docs:
            addr = d.get("road_address_name") or d.get("address_name", "")
            PLACE_CACHE[d["place_name"]] = {
                "address": addr,
                "url": d.get("place_url", ""),
                "category": d.get("category_name", ""),
                "lat": float(d["y"]),
                "lng": float(d["x"]),
            }
            lines.append(f"- {d['place_name']} | {d.get('category_name', '')} | {addr} | {d.get('place_url', '')}")
    return "\n".join(lines)


def normalize_time(t: str) -> str:
    """모델이 '아침', '야간'처럼 다르게 써도 네 가지 중 하나로 맞춘다."""
    for key, value in (("오전", "오전"), ("아침", "오전"), ("점심", "점심"), ("낮", "점심"),
                       ("오후", "오후"), ("저녁", "저녁"), ("밤", "저녁"), ("야간", "저녁")):
        if key in t:
            return value
    return "오후"


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def find_place(name: str) -> dict | None:
    """일정에 쓴 장소 이름으로 검색 결과(좌표)를 찾는다. 정확히 같으면 우선, 아니면 서로 포함하는 것."""
    key = _norm(name)
    with _LOCK:
        items = list(PLACE_CACHE.items())
    for k, v in items:
        if _norm(k) == key:
            return v
    for k, v in items:
        nk = _norm(k)
        if nk and key and (nk in key or key in nk):
            return v
    return None


WORKER_PROMPT = (
    "당신은 여행 일정 작성자입니다. 주어진 도시와 테마로 하루 일정을 오전/점심/오후/저녁으로 나눠 씁니다.\n"
    "규칙:\n"
    "1) 장소는 반드시 search_places 도구로 검색해서 나온 곳만 사용합니다. 검색 결과에 없는 장소를 지어내지 않습니다.\n"
    "2) 도구는 2~4번만 호출합니다. (예: 오전 명소, 점심 식당, 저녁 식당) 이미 찾은 곳은 다시 검색하지 않습니다.\n"
    "   검색이 끝나면 곧바로 최종 일정을 작성합니다. 시간대는 '오전', '점심', '오후', '저녁' 중 하나로만 씁니다.\n"
    "3) 장소 이름은 검색 결과에 나온 이름을 글자 그대로 씁니다.\n"
    "4) 이동이 길어지지 않게 가까운 곳끼리 묶습니다."
)

MAX_ROUNDS = 4   # 도구 호출 라운드 상한. 수업 5장 "도구 호출 횟수에 제한을 두고 싶으면 직접 만든다"에 해당


def write_day_plan(question: str) -> DayPlan:
    """도구 루프를 직접 돌린다: (모델 -> 도구 실행) 을 최대 MAX_ROUNDS 번만 반복한 뒤 최종 일정을 받는다."""
    messages = [SystemMessage(WORKER_PROMPT), HumanMessage(question)]
    llm = get_llm().bind_tools([search_places])
    for round_no in range(1, MAX_ROUNDS + 1):
        reply = llm.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:          # 더 검색할 게 없다고 판단하면 끝
            break
        for call in reply.tool_calls:     # 모델은 '요청'만 하고, 실행은 코드가 한다
            print(f"   [검색 {round_no}회차] {call['args']}")
            messages.append(ToolMessage(content=search_places.invoke(call["args"]), tool_call_id=call["id"]))
    messages.append(HumanMessage("검색이 끝났습니다. 검색 결과에 나온 장소만 사용해서 하루 일정을 형식에 맞게 작성하세요."))
    return get_llm().with_structured_output(DayPlan).invoke(messages)


# ---------- 노드 ----------
def orchestrator(state: State) -> dict:
    planner = get_llm().with_structured_output(Plan)
    prompt = (
        f"{state['city']} {state['days']}일 여행의 날짜별 테마를 정확히 {state['days']}개 만들어 주세요. "
        "이동 동선이 자연스럽도록 가까운 지역끼리 묶고, 테마가 서로 겹치지 않게 해 주세요. "
        "날짜마다 둘러볼 동네(지역명)나 장소 종류가 달라야 합니다. "
        "읍·면처럼 작은 지역이라 볼거리가 적으면 가까운 이웃 지역까지 넓혀서 날짜마다 다른 지역을 배정하고, "
        "테마 문구에 그 지역명을 넣어 주세요."
    )
    themes = planner.invoke(prompt).themes
    if len(themes) < state["days"]:
        raise ValueError(f"테마가 {len(themes)}개뿐입니다 (필요: {state['days']}개). 다시 실행해 보세요.")
    themes = [clean_theme(t) for t in themes[: state["days"]]]
    return {"themes": themes}


def clean_theme(t: str) -> str:
    """모델이 '1일차: 안중 식물원 산책'이나 '안중 식물원 산책: 긴 설명'처럼 써도 짧은 테마만 남긴다.
    앞에 붙은 '1일차', 'Day 1' 같은 날짜 표시는 먼저 떼어 낸다 (안 떼면 ':' 앞의 '1일차'만 남는다)."""
    body = re.sub(r"^\s*(\d+\s*일\s*차|day\s*\d+)\s*[:：\-–.)]?\s*", "", t, flags=re.IGNORECASE)
    short = body.split(":")[0].strip() or body.strip() or t.strip()
    return short[:25]


def assign_workers(state: State) -> list[Send]:
    themes = state["themes"]
    return [
        Send("worker", {"city": state["city"], "day": i, "theme": theme,
                        "other_themes": [t for j, t in enumerate(themes, start=1) if j != i]})
        for i, theme in enumerate(themes, start=1)
    ]


def place_key(slot: dict) -> str:
    """같은 장소인지 판단하는 열쇠: 좌표가 있으면 좌표, 없으면 띄어쓰기를 뺀 이름."""
    if slot.get("lat") is not None:
        return f"{slot['lat']:.5f},{slot['lng']:.5f}"
    return _norm(slot["name"])


def make_day(city: str, day_no: int, theme: str, other_themes: list[str], exclude: list[str]) -> dict:
    """하루 일정을 만들어 앱이 쓰는 dict 형태로 돌려준다. exclude 에 있는 장소는 쓰지 말라고 알려 준다."""
    question = f"도시: {city}\n{day_no}일차 테마: {theme}\n"
    if other_themes:
        question += f"다른 날 테마(이 날과 겹치지 않게 할 것): {', '.join(other_themes)}\n"
    question += "이 테마로 하루 일정을 써 주세요."
    if exclude:
        question += (
            "\n다음 장소는 이미 다른 날 일정에 들어 있으니 절대 쓰지 마세요: " + ", ".join(exclude) +
            "\n같은 곳이 또 나오지 않도록 검색어(동네 이름, 장소 종류)를 바꿔서 검색하세요."
        )
    day = {"day": day_no, "theme": theme, "slots": [], "error": ""}
    try:
        plan = write_day_plan(question)
        for s in plan.slots:
            info = find_place(s.place_name) or {}
            day["slots"].append({
                "time": normalize_time(s.time),
                "name": s.place_name,
                "description": s.description,
                "address": info.get("address", ""),
                "url": info.get("url", ""),
                "category": info.get("category", ""),
                "lat": info.get("lat"),
                "lng": info.get("lng"),
            })
    except Exception as e:
        day["error"] = f"일정 작성 실패: {e}"
    return day


def worker(state: WorkerState) -> dict:
    day = make_day(state["city"], state["day"], state["theme"], state.get("other_themes", []), [])
    return {"plans": [day]}


def combine(state: State) -> dict:
    """워커들은 동시에 일하느라 서로의 결과를 모른다. 그래서 작은 지역에서는 검색 결과가 같아
    날짜마다 같은 장소가 나오기 쉽다. 합칠 때 앞 날짜에 이미 나온 장소가 있으면
    그 날만 '이 장소들은 빼고' 다시 쓰게 하고(1번), 그래도 남은 중복은 코드로 뺀다."""
    days = sorted(state["plans"], key=lambda d: d["day"])
    used: dict[str, str] = {}          # place_key -> 장소 이름 (앞 날짜들에서 쓴 곳)
    result = []
    for d in days:
        if used and any(place_key(s) in used for s in d["slots"]):
            print(f"   [중복] {d['day']}일차에 앞 날짜와 같은 장소가 있어 다시 작성합니다")
            others = [x["theme"] for x in days if x["day"] != d["day"]]
            retry = make_day(state["city"], d["day"], d["theme"], others, list(used.values()))
            if not retry["error"]:
                d = retry
        # 다시 써도 남은 중복, 그리고 같은 날 안의 중복은 뺀다
        kept, seen_today = [], set()
        for s in d["slots"]:
            k = place_key(s)
            if k in used or k in seen_today:
                continue
            seen_today.add(k)
            kept.append(s)
        if len(kept) < len(d["slots"]) and not kept and not d["error"]:
            d["error"] = "다른 날과 겹치지 않는 장소를 찾지 못했습니다. 다시 실행해 보세요."
        d = {**d, "slots": kept}
        for s in kept:
            used[place_key(s)] = s["name"]
        result.append(d)
    return {"result": result}


builder = StateGraph(State)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("combine", combine)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", assign_workers, ["worker"])
builder.add_edge("worker", "combine")
builder.add_edge("combine", END)
graph = builder.compile()


# ---------- 마음에 안 드는 장소를 근처의 다른 곳으로 바꾸기 (앱의 '다른 곳 추천' 버튼) ----------
# 일정 전체를 다시 만들면 모델이 같은 검색어로 같은 곳을 또 고르기 쉽다.
# 그래서 바꿀 장소 하나만, 카카오 '카테고리 검색'으로 그 근처의 같은 종류(식당/볼거리) 장소를 찾아 바꾼다.
# 모델을 부르지 않으므로 빠르고 비용이 들지 않는다.
CATEGORY_BY_TIME = {
    "점심": ["FD6"],                 # 음식점
    "저녁": ["FD6"],
    "오전": ["AT4", "CT1", "CE7"],   # 관광명소, 문화시설, 카페
    "오후": ["AT4", "CT1", "CE7"],
}


def _kind(category: str) -> str:
    """'음식점 > 한식 > 해장국' -> '해장국'. 같은 종류인지 비교할 때 쓴다."""
    parts = [p.strip() for p in category.split(">") if p.strip()]
    return parts[-1] if parts else ""


def short_category(category: str) -> str:
    """'음식점 > 한식 > 해장국' -> '한식 · 해장국' (화면 설명용)."""
    parts = [p.strip() for p in category.split(">") if p.strip()]
    return " · ".join(parts[1:] or parts)


def search_category(code: str, lat: float, lng: float, radius: int = 5000) -> list[dict]:
    """카카오 카테고리 검색: (lat, lng) 근처의 해당 종류 장소를 가까운 순서로 최대 15곳."""
    r = requests.get(
        "https://dapi.kakao.com/v2/local/search/category.json",
        headers={"Authorization": f"KakaoAK {os.environ['KAKAO_REST_API_KEY']}"},
        params={"category_group_code": code, "x": lng, "y": lat, "radius": radius, "sort": "distance", "size": 15},
        timeout=10,
    )
    r.raise_for_status()
    out = []
    for d in r.json().get("documents", []):
        out.append({
            "name": d["place_name"],
            "address": d.get("road_address_name") or d.get("address_name", ""),
            "url": d.get("place_url", ""),
            "category": d.get("category_name", ""),
            "lat": float(d["y"]),
            "lng": float(d["x"]),
        })
    return out


def suggest_alternatives(slot: dict, day_slots: list[dict], used_keys: set[str], rejected: set[str]) -> list[dict]:
    """slot 을 대신할 근처 후보를 좋은 순서로 돌려준다.
    - used_keys: 이미 일정(모든 날짜)에 들어간 곳의 place_key 와 띄어쓰기 뺀 이름. 여기 있으면 뺀다.
    - 전에 거절한 곳(rejected, 띄어쓰기 뺀 이름)도 뺀다.
    - 식당이면 지금과 '다른 종류'(예: 해장국이 아닌 곳)를 앞에 둔다."""
    # 기준 위치: 바꿀 장소의 좌표, 없으면 그날 다른 장소들의 가운데
    if slot.get("lat") is not None:
        lat, lng = slot["lat"], slot["lng"]
    else:
        pts = [(s["lat"], s["lng"]) for s in day_slots if s.get("lat") is not None]
        if not pts:
            return []
        lat, lng = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    found: list[dict] = []
    for code in CATEGORY_BY_TIME.get(slot["time"], ["AT4", "CT1", "CE7"]):
        found += search_category(code, lat, lng)

    current_kind = _kind(slot.get("category", ""))
    seen, candidates = set(), []
    for p in found:
        key = place_key(p)
        if key in used_keys or _norm(p["name"]) in used_keys or key in seen or _norm(p["name"]) in rejected:
            continue
        seen.add(key)
        candidates.append(p)
    # 다른 종류를 먼저, 같은 종류는 뒤로 (안정 정렬이라 가까운 순서는 유지된다)
    candidates.sort(key=lambda p: current_kind != "" and _kind(p["category"]) == current_kind)
    for p in candidates:
        p["description"] = f"{short_category(p['category'])} · 다시 추천받은 곳"
    return candidates


# ---------- Google 평점·리뷰 수 ----------
# 카카오 장소 API에는 평점이 없어서 Google Places API(New) 의 Text Search 로 같은 장소를 찾아 붙인다.
# GOOGLE_MAPS_API_KEY 가 없으면 아무것도 하지 않는다 (평점 없이도 앱은 그대로 동작).
_RATING_CACHE: dict[str, dict] = {}
MATCH_DISTANCE_M = 300   # Google 결과가 카카오 좌표에서 이 거리 안일 때만 같은 장소로 본다


def _distance_m(lat1, lng1, lat2, lng2) -> float:
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def google_rating(name: str, address: str, lat: float | None, lng: float | None) -> dict:
    """{'rating': 4.3, 'count': 128, 'url': ...} 또는 찾지 못하면 {}."""
    key = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not key:
        return {}
    cache_key = f"{_norm(name)}|{lat}|{lng}"
    if cache_key in _RATING_CACHE:
        return _RATING_CACHE[cache_key]

    body = {"textQuery": f"{name} {address}".strip(), "languageCode": "ko", "maxResultCount": 3}
    if lat is not None:
        body["locationBias"] = {"circle": {"center": {"latitude": lat, "longitude": lng}, "radius": 1000.0}}
    try:
        r = requests.post(
            "https://places.googleapis.com/v1/places:searchText",
            headers={
                "X-Goog-Api-Key": key,
                # 필요한 칸만 요청한다 (요청한 칸에 따라 요금이 정해진다)
                "X-Goog-FieldMask": "places.displayName,places.location,places.rating,"
                                    "places.userRatingCount,places.googleMapsUri",
            },
            json=body,
            timeout=10,
        )
        r.raise_for_status()
        places = r.json().get("places", [])
    except Exception as e:
        print(f"   [Google 평점 실패] {name}: {e}")
        return {}   # 실패는 캐시하지 않는다 (다음에 다시 시도)

    found = {}
    for p in places:
        loc = p.get("location", {})
        if lat is not None and "latitude" in loc:
            if _distance_m(lat, lng, loc["latitude"], loc["longitude"]) > MATCH_DISTANCE_M:
                continue   # 이름은 비슷해도 다른 동네의 같은 이름 가게일 수 있다
        found = {"rating": p.get("rating"), "count": p.get("userRatingCount", 0),
                 "url": p.get("googleMapsUri", "")}
        break
    _RATING_CACHE[cache_key] = found
    return found


def add_ratings(slots: list[dict]) -> None:
    """slot 마다 rating / rating_count / google_url 을 채운다. 여러 곳을 동시에 조회한다."""
    todo = [s for s in slots if "rating" not in s]
    if not todo or not os.environ.get("GOOGLE_MAPS_API_KEY"):
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda s: google_rating(s["name"], s.get("address", ""), s.get("lat"), s.get("lng")), todo))
    for s, g in zip(todo, results):
        s["rating"] = g.get("rating")
        s["rating_count"] = g.get("count", 0)
        s["google_url"] = g.get("url", "")


def run_planner(city: str, days: int) -> list[dict]:
    """앱에서 부르는 함수: 도시와 기간을 주면 일차별 일정(장소 좌표 포함)을 돌려준다."""
    PLACE_CACHE.clear()
    out = graph.invoke({"city": city, "days": days, "plans": []})
    return out["result"]


if __name__ == "__main__":
    for d in run_planner("부산", 2):
        print(f"\n{d['day']}일차 ({d['theme']}) {d['error']}")
        for s in d["slots"]:
            print(f"  {s['time']}: {s['name']} ({s['lat']}, {s['lng']}) - {s['description']}")
