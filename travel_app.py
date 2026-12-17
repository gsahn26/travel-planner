"""여행 일정 플래너 - 웹 앱 (일정 글 + 지도)

실행:  streamlit run travel_app.py
필요:  pip install streamlit folium streamlit-folium
"""
import hashlib
import html
import math
import os

import folium
import streamlit as st
from streamlit_folium import st_folium

COLORS = ["#E5484D", "#3E63DD", "#30A46C", "#8E4EC6", "#F76B15", "#12A594", "#D6409F"]
TIME_ICON = {"오전": "🌅", "점심": "🍚", "오후": "☀️", "저녁": "🌙"}


def zoom_for(points: list[tuple[float, float]], width_px: int, height_px: int) -> int:
    """장소들이 지도 한 화면에 다 들어오는 확대 수준을 계산한다.
    fit_bounds 는 숨겨진 탭 안에서 그려질 때 지도 크기를 0으로 알아 최대로 확대해 버리므로 쓰지 않는다."""
    if len(points) < 2:
        return 15
    lats = [p[0] for p in points]
    lngs = [p[1] for p in points]

    def merc(lat):  # 위도를 지도(메르카토르) 위의 세로 위치로 바꾼다
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    lng_span = max(max(lngs) - min(lngs), 1e-6) / 360
    lat_span = max(merc(max(lats)) - merc(min(lats)), 1e-6) / (2 * math.pi)
    margin = 0.8  # 가장자리 마커가 잘리지 않게 여유를 둔다
    z = min(math.log2(width_px * margin / 256 / lng_span), math.log2(height_px * margin / 256 / lat_span))
    return max(3, min(15, math.floor(z)))


def places_sig(days_data: list[dict]) -> str:
    """일정 장소가 바뀌면 달라지는 짧은 표식. 지도 key 에 넣어서, 장소를 바꾸면 지도를 새로 그리게 한다
    (st_folium 은 key 가 같으면 처음 그린 지도를 그대로 둔다)."""
    names = "|".join(s["name"] for d in days_data for s in d["slots"])
    return hashlib.md5(names.encode()).hexdigest()[:8]


def make_map(days_data: list[dict], only_day: int | None = None, width_px: int = 700, height_px: int = 460):
    """일정에 들어간 장소를 번호 마커로 찍고, 같은 날 장소는 선으로 잇는다."""
    selected = [d for d in days_data if only_day is None or d["day"] == only_day]
    points = [(s["lat"], s["lng"]) for d in selected for s in d["slots"] if s["lat"] is not None]
    if not points:
        return None

    lats = [p[0] for p in points]
    lngs = [p[1] for p in points]
    center = ((min(lats) + max(lats)) / 2, (min(lngs) + max(lngs)) / 2)
    m = folium.Map(location=center, zoom_start=zoom_for(points, width_px, height_px), control_scale=True)

    for d in selected:
        color = COLORS[(d["day"] - 1) % len(COLORS)]
        coords = []
        number = 0
        for s in d["slots"]:
            if s["lat"] is None:
                continue
            number += 1
            coords.append((s["lat"], s["lng"]))
            popup = (
                f"<b>{d['day']}일차 {html.escape(s['time'])}</b><br>{html.escape(s['name'])}<br>"
                f"<small>{html.escape(s['address'])}</small>"
            )
            if s["url"]:
                popup += f"<br><a href='{html.escape(s['url'])}' target='_blank'>카카오맵에서 보기</a>"
            marker_html = (
                f"<div style='background:{color};color:white;border-radius:50%;width:26px;height:26px;"
                f"line-height:26px;text-align:center;font-weight:bold;border:2px solid white;"
                f"box-shadow:0 1px 4px rgba(0,0,0,.4)'>{number}</div>"
            )
            folium.Marker(
                (s["lat"], s["lng"]),
                tooltip=f"{d['day']}일차 {number}. {s['name']}",
                popup=folium.Popup(popup, max_width=260),
                icon=folium.DivIcon(html=marker_html, icon_size=(26, 26), icon_anchor=(13, 13)),
            ).add_to(m)
        if len(coords) > 1:
            folium.PolyLine(coords, color=color, weight=3, opacity=0.7).add_to(m)
    return m


def swap_slot(day_no: int, slot_idx: int):
    """'다른 곳' 버튼: 이 장소를 근처의 다른 후보로 바꾼다. 거절한 곳은 기억해 두고 다시 내놓지 않는다."""
    from travel_planner_core import _norm, add_ratings, place_key, suggest_alternatives

    result = st.session_state["result"]
    day = next(d for d in result if d["day"] == day_no)
    old = day["slots"][slot_idx]
    rejected = set(old.get("rejected", [])) | {_norm(old["name"])}
    # 일정에 이미 있는 곳: 좌표와 이름 둘 다로 알아본다
    used = {place_key(s) for d in result for s in d["slots"]} | {_norm(s["name"]) for d in result for s in d["slots"]}

    # 한 번 찾아 둔 후보가 남아 있으면 그걸 쓰고(빠름, 검색 비용 없음), 없으면 새로 찾는다
    alts = [p for p in old.get("alternatives", [])
            if place_key(p) not in used and _norm(p["name"]) not in used and _norm(p["name"]) not in rejected]
    if not alts:
        try:
            alts = suggest_alternatives(old, day["slots"], used, rejected)
        except Exception as e:
            st.session_state["swap_msg"] = f"후보를 찾지 못했습니다: {e}"
            return
    if not alts:
        st.session_state["swap_msg"] = f"{old['time']} 근처에서 더 추천할 곳이 없어요."
        return

    new = alts[0]
    day["slots"][slot_idx] = {
        "time": old["time"],
        "name": new["name"],
        "description": new["description"],
        "address": new["address"],
        "url": new["url"],
        "category": new["category"],
        "lat": new["lat"],
        "lng": new["lng"],
        "rejected": sorted(rejected),
        "alternatives": alts[1:],
    }
    add_ratings([day["slots"][slot_idx]])
    st.session_state["swap_msg"] = f"{old['name']} → {new['name']} 으로 바꿨어요."


def rating_text(s: dict) -> str:
    """'  \n⭐ 4.3 · 리뷰 128개 (Google)' 처럼 붙일 글. 조회를 안 했으면(키 없음) 빈 글."""
    if "rating" not in s:
        return ""
    if s["rating"] is None:
        return "  \nGoogle 평점 정보 없음"
    text = f"⭐ {s['rating']:.1f} · 리뷰 {s['rating_count']:,}개"
    if s.get("google_url"):
        text = f"[{text} (Google)]({s['google_url']})"
    else:
        text += " (Google)"
    return "  \n" + text


def show_day(d: dict):
    left, right = st.columns([2, 3])
    with left:
        st.markdown(f"#### {d['day']}일차 · {d['theme']}")
        if d["error"]:
            st.error(d["error"])
        for i, s in enumerate(d["slots"]):
            name = f"[{s['name']}]({s['url']})" if s["url"] else s["name"]
            title_col, btn_col = st.columns([4, 1.3], vertical_alignment="center")
            title_col.markdown(f"**{TIME_ICON.get(s['time'], '')} {s['time']}** · {name}")
            btn_col.button("🔄 다른 곳", key=f"swap_{d['day']}_{i}", on_click=swap_slot, args=(d["day"], i),
                           help="근처의 다른 곳으로 바꿉니다 (식당이면 다른 종류 먼저)")
            st.caption(f"{s['description']}  \n{s['address']}" + rating_text(s))
            if s["lat"] is None:
                st.caption("⚠️ 좌표를 찾지 못해 지도에는 표시되지 않았습니다.")
    with right:
        total = len(d["slots"])
        matched = sum(1 for s in d["slots"] if s["lat"] is not None)
        st.caption(f"일정 장소 {total}곳 중 지도에 표시된 곳: {matched}곳")
        m = make_map([d])
        if m is None:
            if total == 0:
                st.warning("이 날은 일정이 만들어지지 않아 표시할 장소가 없습니다. 위의 에러 문구를 확인하세요.")
            else:
                st.warning("일정 장소의 좌표를 찾지 못했습니다. 모델이 쓴 장소 이름이 검색 결과와 달랐을 수 있습니다.")
        else:
            st_folium(m, height=460, use_container_width=True, returned_objects=[], key=f"map_day_{d['day']}_{places_sig([d])}")


def main():
    st.set_page_config(page_title="여행 일정 플래너", page_icon="🧳", layout="wide")
    st.title("🧳 여행 일정 플래너")
    st.caption("LangGraph 오케스트레이터-워커 · 카카오 장소 검색 · 날짜 수만큼 워커가 동시에 일정을 씁니다")

    with st.sidebar:
        st.header("여행 조건")
        city = st.text_input("도시", value="부산")
        days = st.slider("기간 (일)", 1, 7, 2)

        # 키는 환경변수에 있으면 그대로 쓰고, 없을 때만 입력받는다 (화면에 안 보임)
        for name, label in (("OPENAI_API_KEY", "OpenAI API 키"), ("KAKAO_REST_API_KEY", "카카오 REST API 키")):
            if not os.environ.get(name):
                value = st.text_input(label, type="password", key=name)
                if value:
                    os.environ[name] = value
        # Google 키는 선택: 있으면 평점·리뷰 수를 보여 주고, 없어도 일정은 만들 수 있다
        if not os.environ.get("GOOGLE_MAPS_API_KEY"):
            value = st.text_input("Google Maps API 키 (선택, 평점용)", type="password", key="GOOGLE_MAPS_API_KEY")
            if value:
                os.environ["GOOGLE_MAPS_API_KEY"] = value
        keys_ok = all(os.environ.get(n) for n in ("OPENAI_API_KEY", "KAKAO_REST_API_KEY"))
        run = st.button("일정 만들기", type="primary", disabled=not keys_ok or not city.strip())
        if not keys_ok:
            st.info("키 두 개를 입력하면 버튼이 켜집니다.")

    if run:
        from travel_planner_core import run_planner  # 키 설정 후에 불러온다

        with st.spinner(f"{city} {days}일 일정을 만드는 중... (워커 {days}개가 동시에 일하고 있어요)"):
            try:
                result = run_planner(city.strip(), days)
                from travel_planner_core import add_ratings
                add_ratings([s for d in result for s in d["slots"]])   # Google 키가 없으면 그냥 넘어간다
                st.session_state["result"] = result
                st.session_state["title"] = f"{city.strip()} {days}일"
                st.session_state["view"] = "전체 지도"   # 새 일정은 전체 지도부터 (날짜 수가 줄어도 안전)
            except Exception as e:
                st.session_state.pop("result", None)
                st.error(f"일정을 만들지 못했습니다: {e}")

    result = st.session_state.get("result")
    if not result:
        st.info("왼쪽에서 도시와 기간을 정하고 '일정 만들기'를 눌러 보세요.")
        return

    st.success(f"{st.session_state['title']} 일정 완성 · 워커 {len(result)}개가 실행되었습니다")
    if msg := st.session_state.pop("swap_msg", None):
        st.toast(msg)
    # st.tabs 는 모든 탭을 한꺼번에 그리고 안 보이는 탭은 숨겨 두는데, 숨겨진 채 그려진 지도는
    # 크기를 0으로 알아 회색으로 비거나 엉뚱하게 확대된다. 그래서 고른 화면 하나만 그린다.
    views = ["전체 지도"] + [f"{d['day']}일차" for d in result]
    view = st.radio("보기", views, horizontal=True, label_visibility="collapsed", key="view")
    if view == "전체 지도" or view not in views:
        m = make_map(result, width_px=1100, height_px=520)
        if m is None:
            st.info("지도에 표시할 장소가 없습니다.")
        else:
            st_folium(m, height=520, use_container_width=True, returned_objects=[], key=f"map_all_{places_sig(result)}")
            st.caption("색깔은 날짜, 번호는 그날의 방문 순서입니다. 마커를 누르면 카카오맵 링크가 나옵니다.")
    else:
        show_day(result[views.index(view) - 1])


main()
