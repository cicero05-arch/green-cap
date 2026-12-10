# -*- coding: utf-8 -*-
"""
한국형 공공건축물 옥상녹화 주간 열환경 분석 웹앱
수업 개념: 전도·대류(U-value), 일사 흡수, 자연환기(ACH), 1R1C 과도 열전달
주의: 교육·초기설계용 단순화 모델이며 법정 에너지해석/실측 성능평가를 대체하지 않습니다.
"""
from datetime import date, timedelta
import math
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="그린루프 | 공공건축물 열환경 분석", page_icon="🌿", layout="wide")

# ----------------------------- 지역 데이터 -----------------------------
LOCATIONS = {
    "서울": (37.5665, 126.9780),
    "인천": (37.4563, 126.7052),
    "수원": (37.2636, 127.0286),
    "춘천": (37.8813, 127.7298),
    "강릉": (37.7519, 128.8761),
    "대전": (36.3504, 127.3845),
    "청주": (36.6424, 127.4890),
    "전주": (35.8242, 127.1480),
    "광주": (35.1595, 126.8526),
    "대구": (35.8714, 128.6014),
    "울산": (35.5384, 129.3114),
    "부산": (35.1796, 129.0756),
    "목포": (34.8118, 126.3922),
    "제주": (33.4996, 126.5312),
}

def get_weather(city, lat, lon, selected_date, mode):
    """Open-Meteo 시간별 기온·일사량·풍속. 자동조회 실패 시 수동자료 사용."""
    today = date.today()
    if selected_date < today:
        endpoint = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": selected_date.isoformat(),
            "end_date": selected_date.isoformat(),
            "hourly": "temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation,wind_speed_10m",
            "timezone": "Asia/Seoul"
        }
        source = "Open-Meteo 과거 기상 재분석자료(ERA5 계열)"
    else:
        endpoint = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation,wind_speed_10m",
            "timezone": "Asia/Seoul", "forecast_days": 7
        }
        source = "Open-Meteo 예보자료"
    response = requests.get(endpoint, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()["hourly"]
    df = pd.DataFrame({
        "시각": pd.to_datetime(payload["time"]),
        "외기온도(℃)": payload["temperature_2m"],
        "수평면일사량(W/㎡)": payload["shortwave_radiation"],
        "직달일사량(W/㎡)": payload["direct_radiation"],
        "산란일사량(W/㎡)": payload["diffuse_radiation"],
        "풍속(m/s)": np.array(payload["wind_speed_10m"]) / 3.6
    })
    df = df[df["시각"].dt.date == selected_date].copy()
    if df.empty:
        raise ValueError("선택한 날짜의 시간별 자료가 없습니다.")
    return df.reset_index(drop=True), source

def simulate(df, p):
    """시간별 지붕 표면 간이 열수지 + 실내 1R1C 명시적 시간적분."""
    dt = 3600.0
    area = p["roof_area"]
    green_area = area * p["green_fraction"]
    conventional_area = area - green_area
    # 수업자료: R_total = Rsi + Σ(d/λ) + Rso, U=1/R_total
    r_layers = p["rsi"] + sum(d / k for d, k in p["roof_layers"]) + p["rso"]
    u_roof = 1.0 / r_layers
    # 지붕을 제외한 외피 열손실계수
    h_opaque = p["wall_area"] * p["wall_u"] + p["window_area"] * p["window_u"]
    # 수업자료 Part 2: 환기 열손실계수 = 0.33 × ACH × 체적 (W/K)
    h_vent = 0.33 * p["ach"] * p["volume"]
    h_total = h_opaque + h_vent + area * u_roof
    # 실내 유효 열용량(J/K): 공기뿐 아니라 내장재·가구의 열관성을 대표하는 입력값
    capacitance = p["effective_capacity_mj"] * 1e6
    indoor_base = p["initial_indoor"]
    indoor_green = p["initial_indoor"]
    rows = []
    for _, row in df.iterrows():
        tout = float(row["외기온도(℃)"])
        solar = max(0.0, float(row["수평면일사량(W/㎡)"]))
        wind = max(0.0, float(row["풍속(m/s)"]))
        # 외부 대류계수의 단순 경험식. 수업의 Qcv=A·hc·ΔT 구조 사용
        h_out = max(8.0, 5.7 + 3.8 * wind)
        # 기본 지붕(어두운 방수층)과 녹화지붕의 유효 흡수율
        alpha_base = p["base_absorptivity"]
        alpha_green = p["green_absorptivity"]
        # 증발산 냉각은 일사량의 일정 비율을 잠열로 전환하는 단순화 계수
        evap_fraction = p["evap_fraction"] if p["irrigation"] else p["dry_evap_fraction"]
        latent_wm2 = solar * evap_fraction * p["evap_efficiency"]
        # 표면 열수지의 간이 정상해: 흡수일사 - 잠열 = 외기대류 + 지붕전도
        t_surface_base = tout + (alpha_base * solar) / (h_out + u_roof)
        t_surface_green = tout + max(0.0, alpha_green * solar - latent_wm2) / (h_out + u_roof)
        # 혼합지붕: 녹화면적/비녹화면적 각각의 지붕 전도열
        q_roof_base = area * u_roof * (t_surface_base - indoor_base)
        q_roof_green = (
            conventional_area * u_roof * (t_surface_base - indoor_green)
            + green_area * u_roof * (t_surface_green - indoor_green)
        )
        # 벽·창 및 환기 열유입(외기와 실내의 차이)
        q_other_base = (h_opaque + h_vent) * (tout - indoor_base)
        q_other_green = (h_opaque + h_vent) * (tout - indoor_green)
        # 내부발열(인원·조명·기기)을 주간 일정 입력으로 반영
        q_base = q_roof_base + q_other_base + p["internal_gain"]
        q_green = q_roof_green + q_other_green + p["internal_gain"]
        indoor_base += (q_base / capacitance) * dt
        indoor_green += (q_green / capacitance) * dt
        rows.append({
            "시각": row["시각"], "외기온도(℃)": tout,
            "일사량(W/㎡)": solar, "풍속(m/s)": wind,
            "기존 지붕 표면온도(℃)": t_surface_base,
            "옥상녹화 표면온도(℃)": (conventional_area*t_surface_base + green_area*t_surface_green)/area,
            "기존 지붕 실내온도(℃)": indoor_base,
            "옥상녹화 실내온도(℃)": indoor_green,
            "기존 지붕 지붕열유입(W)": q_roof_base,
            "옥상녹화 지붕열유입(W)": q_roof_green
        })
    out = pd.DataFrame(rows)
    # 분석시간은 사용자 지정 주간 이용시간으로 제한
    out = out[(out["시각"].dt.hour >= p["use_start"]) & (out["시각"].dt.hour < p["use_end"])].copy()
    return out, u_roof, h_vent

# ----------------------------- 화면 -----------------------------
st.title("🌿 그린루프 | 공공건축물 옥상녹화 열환경 분석")
st.caption("어린이집·경로당 등 주간 이용 공공건축물의 옥상녹화 적용 전후를 비교하는 교육·초기설계용 도구")
st.info("분석 범위: 주간 시간대의 지붕 표면온도, 지붕 열유입량, 실내온도 변화. 결과는 입력 가정과 단순화 모델에 따른 비교값이며 실측값이나 법정 에너지성능평가 결과가 아닙니다.")

with st.sidebar:
    st.header("① 건축물 및 기상 조건")
    facility = st.selectbox("건축물 유형", ["어린이집", "경로당", "기타 공공건축물"])
    city = st.selectbox("지역", list(LOCATIONS.keys()), index=0)
    lat0, lon0 = LOCATIONS[city]
    lat = st.number_input("위도", value=float(lat0), format="%.4f")
    lon = st.number_input("경도", value=float(lon0), format="%.4f")
    selected_date = st.date_input("분석 날짜", value=date(2025, 8, 15), min_value=date(1940,1,1), max_value=date.today()+timedelta(days=6))
    weather_mode = st.radio("기상자료 방식", ["자동 조회 후 직접 수정", "직접 입력"], index=0)
    st.caption("자동 조회는 Open-Meteo의 시간별 기온·일사량·풍속을 사용합니다. 한국 기상청 ASOS 관측자료와 동일한 자료는 아닙니다.")
    st.divider()
    st.header("② 건축물 규모")
    roof_area = st.number_input("전체 지붕 면적 (㎡)", 20.0, 10000.0, 300.0, 10.0)
    green_fraction_pct = st.slider("옥상녹화 적용 비율 (%)", 0, 100, 80, 5)
    wall_area = st.number_input("외벽 면적 (㎡)", 20.0, 10000.0, 250.0, 10.0)
    window_area = st.number_input("창 면적 (㎡)", 1.0, 2000.0, 45.0, 1.0)
    volume = st.number_input("실내 체적 (㎥)", 50.0, 50000.0, 900.0, 50.0)
    st.divider()
    st.header("③ 기존 건물 외피")
    wall_u = st.number_input("외벽 열관류율 U (W/㎡K)", 0.1, 5.0, 0.45, 0.05)
    window_u = st.number_input("창 열관류율 U (W/㎡K)", 0.5, 7.0, 2.0, 0.1)
    ach = st.number_input("환기회수 ACH (회/h)", 0.0, 10.0, 1.0, 0.1)
    initial_indoor = st.number_input("초기 실내온도 (℃)", 10.0, 40.0, 26.0, 0.5)
    effective_capacity_mj = st.number_input("실내 유효 열용량 (MJ/K)", 1.0, 500.0, 30.0, 1.0,
        help="공기와 벽체·바닥·가구의 열관성을 합친 등가값입니다. 실측/설계자료가 없으면 가정값으로 표시하세요.")
    default_gain = {"어린이집": 900.0, "경로당": 600.0, "기타 공공건축물": 750.0}[facility]
    internal_gain = st.number_input("주간 내부발열량 (W)", 0.0, 20000.0, default_gain, 100.0,
        help="시설 유형별 초기 참고값입니다. 실제 재실인원·조명·기기 발열 자료가 있으면 수정하세요.")
    st.caption(f"{facility} 선택에 따른 내부발열 초기 참고값: {default_gain:.0f} W (사용자가 수정 가능)")
    st.divider()
    st.header("④ 지붕 및 녹화층")
    rsi = st.number_input("실내 표면 열저항 Rsi (㎡K/W)", 0.05, 0.3, 0.10, 0.01)
    rso = st.number_input("외기 표면 열저항 Rso (㎡K/W)", 0.02, 0.2, 0.04, 0.01)
    base_layers_text = st.selectbox("기존 지붕 구성(예시)", ["콘크리트 150mm + 단열재 100mm", "콘크리트 180mm + 단열재 120mm", "사용자 지정 단일층"])
    if base_layers_text.startswith("콘크리트 150"):
        roof_layers = [(0.15, 1.6), (0.10, 0.035)]
    elif base_layers_text.startswith("콘크리트 180"):
        roof_layers = [(0.18, 1.6), (0.12, 0.035)]
    else:
        d_custom = st.number_input("지붕층 두께 (m)", 0.01, 1.0, 0.20, 0.01)
        k_custom = st.number_input("지붕층 열전도율 (W/mK)", 0.02, 3.0, 0.20, 0.01)
        roof_layers = [(d_custom, k_custom)]
    st.caption("녹화층은 지붕 위 표면 열수지의 일사 차폐·증발산 효과로 단순 반영합니다. 기존 지붕 단열층 U값과 녹화층 효과를 중복 계산하지 않도록 구성했습니다.")
    base_absorptivity = st.slider("기존 지붕 태양복사 흡수율", 0.1, 0.98, 0.90, 0.01)
    green_absorptivity = st.slider("녹화면 유효 태양복사 흡수율", 0.05, 0.80, 0.25, 0.01)
    soil_depth_cm = st.slider("토양층 두께 (cm) - 참고 입력", 5, 40, 15, 1)
    evap_fraction = st.slider("관수 시 증발산 잠열 전환 비율", 0.0, 0.8, 0.35, 0.05)
    dry_evap_fraction = st.slider("비관수 시 증발산 잠열 전환 비율", 0.0, 0.5, 0.10, 0.05)
    evap_efficiency = st.slider("증발산 유효계수", 0.0, 1.0, 0.70, 0.05)
    irrigation = st.checkbox("분석일 관수 실시", value=True)
    st.divider()
    st.header("⑤ 주간 이용 조건")
    use_start = st.slider("이용 시작 시각", 6, 12, 8)
    use_end = st.slider("이용 종료 시각", 13, 22, 18)
    if use_end <= use_start:
        st.error("이용 종료 시각은 시작 시각보다 늦어야 합니다.")

p = {
    "roof_area": roof_area, "green_fraction": green_fraction_pct/100,
    "wall_area": wall_area, "window_area": window_area, "volume": volume,
    "wall_u": wall_u, "window_u": window_u, "ach": ach,
    "initial_indoor": initial_indoor, "effective_capacity_mj": effective_capacity_mj,
    "internal_gain": internal_gain, "rsi": rsi, "rso": rso, "roof_layers": roof_layers,
    "base_absorptivity": base_absorptivity, "green_absorptivity": green_absorptivity,
    "evap_fraction": evap_fraction, "dry_evap_fraction": dry_evap_fraction,
    "evap_efficiency": evap_efficiency, "irrigation": irrigation,
    "use_start": use_start, "use_end": use_end
}

st.subheader("기상자료")
weather_df = None
weather_source = "사용자 직접 입력"
if weather_mode == "자동 조회 후 직접 수정":
    try:
        with st.spinner("선택한 지역의 시간별 기상자료를 불러오는 중입니다..."):
            weather_df, weather_source = get_weather(city, lat, lon, selected_date, weather_mode)
        st.success(f"기상자료 불러오기 완료 · {weather_source}")
    except Exception as e:
        st.warning(f"자동 기상자료 조회에 실패했습니다: {e}. 아래 표에 직접 입력해 분석할 수 있습니다.")
if weather_df is None:
    hours = pd.date_range(f"{selected_date} 00:00", periods=24, freq="h")
    # 수동입력 기본 예시 프로파일(실측 기상자료가 아님)
    temps = [24,24,23,23,22,22,23,25,27,29,31,32,33,34,34,33,32,31,29,28,27,26,25,24]
    solar = [0,0,0,0,0,0,20,100,250,420,600,720,800,760,650,480,280,100,10,0,0,0,0,0]
    weather_df = pd.DataFrame({"시각":hours, "외기온도(℃)":temps, "수평면일사량(W/㎡)":solar,
                               "직달일사량(W/㎡)":np.array(solar)*0.7,
                               "산란일사량(W/㎡)":np.array(solar)*0.3, "풍속(m/s)": [1.5]*24})
    st.caption("표의 초기값은 테스트용 예시이며 실제 기상 관측값이 아닙니다. 분석 전에 직접 수정하거나 자동 조회를 사용하세요.")

# 자동 조회에서도 표를 직접 편집할 수 있도록 편집기 제공
edited = st.data_editor(
    weather_df,
    use_container_width=True,
    num_rows="fixed",
    column_config={
        "시각": st.column_config.DatetimeColumn("시각", disabled=True, format="MM-DD HH:mm"),
        "외기온도(℃)": st.column_config.NumberColumn("외기온도 (℃)", format="%.1f"),
        "수평면일사량(W/㎡)": st.column_config.NumberColumn("수평면 일사량 (W/㎡)", min_value=0, format="%.0f"),
        "직달일사량(W/㎡)": st.column_config.NumberColumn("직달 일사량 (W/㎡)", min_value=0, format="%.0f"),
        "산란일사량(W/㎡)": st.column_config.NumberColumn("산란 일사량 (W/㎡)", min_value=0, format="%.0f"),
        "풍속(m/s)": st.column_config.NumberColumn("풍속 (m/s)", min_value=0, format="%.1f"),
    }, key="weather_editor"
)

if st.button("🌱 옥상녹화 열환경 분석 실행", type="primary", use_container_width=True):
    if use_end <= use_start:
        st.error("주간 이용시간을 확인하세요.")
    elif green_fraction_pct <= 0:
        st.error("옥상녹화 적용 비율을 1% 이상 설정하세요.")
    elif edited[["외기온도(℃)", "수평면일사량(W/㎡)", "풍속(m/s)"]].isna().any().any():
        st.error("기상자료의 빈칸을 채워주세요.")
    else:
        result, u_roof, h_vent = simulate(edited, p)
        if result.empty:
            st.error("선택한 주간 이용시간에 해당하는 시간별 자료가 없습니다.")
        else:
            st.session_state["result"] = result
            st.session_state["u_roof"] = u_roof
            st.session_state["h_vent"] = h_vent
            st.session_state["source"] = weather_source
            st.session_state["params"] = p

if "result" in st.session_state:
    result = st.session_state["result"]
    u_roof = st.session_state["u_roof"]
    h_vent = st.session_state["h_vent"]
    st.divider()
    st.header("분석 결과")
    mean_surface_base = result["기존 지붕 표면온도(℃)"].mean()
    mean_surface_green = result["옥상녹화 표면온도(℃)"].mean()
    mean_indoor_base = result["기존 지붕 실내온도(℃)"].mean()
    mean_indoor_green = result["옥상녹화 실내온도(℃)"].mean()
    peak_indoor_base = result["기존 지붕 실내온도(℃)"].max()
    peak_indoor_green = result["옥상녹화 실내온도(℃)"].max()
    base_energy = (result["기존 지붕 지붕열유입(W)"].clip(lower=0).sum()/1000)
    green_energy = (result["옥상녹화 지붕열유입(W)"].clip(lower=0).sum()/1000)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("평균 지붕 표면온도 차이", f"{mean_surface_base-mean_surface_green:.2f} ℃", help="기존 지붕 평균 - 옥상녹화 평균")
    c2.metric("평균 실내온도 차이", f"{mean_indoor_base-mean_indoor_green:.2f} ℃", help="기존 지붕 실내 평균 - 옥상녹화 실내 평균")
    c3.metric("최고 실내온도 차이", f"{peak_indoor_base-peak_indoor_green:.2f} ℃")
    c4.metric("지붕 열유입량 차이", f"{base_energy-green_energy:.2f} kWh", help="주간 시간별 양(+)의 지붕 열유입량 단순 합계")
    st.caption(f"지붕 열관류율 U = {u_roof:.3f} W/㎡K · 환기 열손실계수 = {h_vent:.1f} W/K · 기상자료: {st.session_state['source']}")
    tab1,tab2,tab3,tab4 = st.tabs(["실내온도", "지붕 표면온도", "지붕 열유입량", "시간별 데이터"])
    with tab1:
        plot = result.melt(id_vars="시각", value_vars=["기존 지붕 실내온도(℃)","옥상녹화 실내온도(℃)"], var_name="조건", value_name="온도(℃)")
        st.plotly_chart(px.line(plot,x="시각",y="온도(℃)",color="조건",markers=True,title="주간 실내온도 변화"),use_container_width=True)
    with tab2:
        plot = result.melt(id_vars="시각", value_vars=["기존 지붕 표면온도(℃)","옥상녹화 표면온도(℃)"], var_name="조건", value_name="온도(℃)")
        st.plotly_chart(px.line(plot,x="시각",y="온도(℃)",color="조건",markers=True,title="주간 지붕 표면온도 변화"),use_container_width=True)
    with tab3:
        plot = result.melt(id_vars="시각", value_vars=["기존 지붕 지붕열유입(W)","옥상녹화 지붕열유입(W)"], var_name="조건", value_name="열유입(W)")
        st.plotly_chart(px.bar(plot,x="시각",y="열유입(W)",color="조건",barmode="group",title="시간별 지붕 열유입량"),use_container_width=True)
    with tab4:
        st.dataframe(result.round(2),use_container_width=True)
        st.download_button("분석 결과 CSV 다운로드",result.to_csv(index=False).encode("utf-8-sig"),
                           file_name="옥상녹화_열환경_분석결과.csv",mime="text/csv")
    st.subheader("결과 해석 시 유의사항")
    st.markdown(f"""
- 본 시뮬레이션에서 설정한 녹화면적은 **{p['roof_area']*p['green_fraction']:.1f}㎡**입니다.
- 평균 표면온도 차이는 **{mean_surface_base-mean_surface_green:.2f}℃**, 평균 실내온도 차이는 **{mean_indoor_base-mean_indoor_green:.2f}℃**로 계산되었습니다.
- 이 모델은 녹화층의 차폐·증발산 효과를 유효 흡수율과 잠열 전환율로 단순화했습니다. 실제 효과는 식생 종류, 수분함량, 배수층, 토양 열물성, 풍속, 그늘, 시공상태에 따라 달라집니다.
- 실내온도는 1R1C 등가모델의 결과입니다. 건물 전체의 실제 열용량, 냉방기 제어, 창호 일사취득, 재실자 행동, 다실 모델은 상세히 반영하지 않았습니다.
- 따라서 본 결과는 **설계안 간 상대 비교용**이며, 어린이·고령자 건강 위험이나 안전 여부를 판정하는 진단값으로 사용하면 안 됩니다.
""")
    st.download_button("전체 시간별 분석자료 CSV 다운로드",result.to_csv(index=False).encode("utf-8-sig"),
                       file_name="green_roof_korea_results.csv",mime="text/csv")

with st.expander("계산식 및 수업자료 연계"):
    st.markdown("""
**1. 전도 및 열관류율 — 02 정적 전도·대류 Part 1**
- 층별 열저항: `Rᵢ = dᵢ / λᵢ`
- 전체 열저항: `R_total = Rsi + ΣRᵢ + Rso`
- 열관류율: `U = 1 / R_total`
- 열전달량: `Q = U × A × ΔT`

**2. 대류 및 일사 — 02 Part 1, 04 Radiation**
- 대류 열전달: `Qcv = A × hc × ΔT`
- 단파복사 흡수열: `Φsol = A × G × αsol`
- 본 앱은 외부 대류계수 `hc`와 표면 일사흡수·증발산 항을 이용해 지붕 표면온도를 간이 계산합니다.

**3. 환기 — 02 Part 2, 03 Ventilation**
- 환기 열손실계수: `Hvent = 0.33 × ACH × V` (W/K)
- 수업자료의 두 구역 열수지 및 `numpy.linalg.solve(A, b)`는 다중 구역 확장 시 사용할 수 있는 기반입니다. 현재 버전은 한 개 실내존의 1R1C 모델로 단순화했습니다.

**4. 시간별 실내온도 — 05 Transient Conduction**
- 1R1C 에너지 수지: `C × dTi/dt = ΣQ`
- 시간 적분: `Ti(t+Δt) = Ti(t) + [ΣQ/C] × Δt`
- 유효 열용량이 클수록 실내온도 변화가 느려지는 열관성 효과를 반영합니다.

**모델의 한계:** 옥상녹화 토양층의 실제 전도·수분 이동·증발산을 다층 비정상 해석으로 풀지는 않습니다. 토양층 두께는 현재 입력·기록용이며, 녹화층의 영향은 유효 흡수율과 잠열 전환율로 근사합니다. 후속 버전에서는 토양의 열전도율·밀도·비열·수분함량을 입력받는 2R2C 또는 다층 RC 모델로 확장하는 것이 좋습니다.
""")

st.caption("기상자료 자동조회: Open-Meteo API · 본 도구의 계산 알고리즘은 수업자료의 열전달·열수지 개념을 바탕으로 교육용으로 단순화하여 구현했습니다.")
