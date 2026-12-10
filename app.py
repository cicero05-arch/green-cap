# -*- coding: utf-8 -*-
"""Green Cap | 노후 공공건축물 옥상녹화 열환경·대안 검토 도구
교육·초기기획용 간이모델. 구조안전진단·실시설계·견적을 대체하지 않음.
"""
from datetime import date, timedelta
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Green Cap | 옥상녹화 분석", page_icon="🌿", layout="wide")
LOCATIONS = {
    "서울": (37.5665,126.9780), "인천": (37.4563,126.7052), "수원": (37.2636,127.0286),
    "춘천": (37.8813,127.7298), "강릉": (37.7519,128.8761), "대전": (36.3504,127.3845),
    "청주": (36.6424,127.4890), "전주": (35.8242,127.1480), "광주": (35.1595,126.8526),
    "대구": (35.8714,128.6014), "울산": (35.5384,129.3114), "부산": (35.1796,129.0756),
    "목포": (34.8118,126.3922), "제주": (33.4996,126.5312)}

# 연식별 기본 추정치: 실제 건축물 실측/도면값이 아니라 자료가 없을 때 쓰는 시나리오 입력값
AGE_DEFAULTS = {
    "1990년대(1990~1999)": {"wall_u":0.85,"window_u":3.20,"ach":1.50,"capacity":24.0,"roof_layers": [(0.15,1.6),(0.03,0.20)], "roof_label":"콘크리트 150mm + 노후/불명확 단열층 가정"},
    "1980년대(1980~1989)": {"wall_u":1.10,"window_u":4.00,"ach":1.80,"capacity":22.0,"roof_layers": [(0.18,1.6)], "roof_label":"콘크리트 180mm(별도 단열 불명확 가정)"},
    "1970년대(1970~1979)": {"wall_u":1.30,"window_u":4.50,"ach":2.00,"capacity":20.0,"roof_layers": [(0.18,1.6)], "roof_label":"콘크리트 180mm(별도 단열 불명확 가정)"},
    "1969년 이전": {"wall_u":1.50,"window_u":5.00,"ach":2.20,"capacity":18.0,"roof_layers": [(0.20,1.6)], "roof_label":"콘크리트 200mm(별도 단열 불명확 가정)"},
}
# KDS 34 70 46의 유형별 참고 고정하중 수준(kgf/m2 내외)
SYSTEMS = {
    "경량형": {"load":120.0,"cost":219000,"fraction":0.35,"dry":0.07,"evap":0.28,"eff":0.70,"depth":10,
              "desc":"저토심·초화류 중심, 구조 부담을 상대적으로 낮춘 생태형"},
    "혼합형": {"load":200.0,"cost":280000,"fraction":0.48,"dry":0.10,"evap":0.34,"eff":0.72,"depth":20,
              "desc":"경량형과 이용형 요소를 절충한 유형"},
    "중량형": {"load":300.0,"cost":380000,"fraction":0.58,"dry":0.12,"evap":0.38,"eff":0.75,"depth":25,
              "desc":"두꺼운 식생기반과 이용공간을 고려하는 유형"},
}

def get_weather(lat, lon, day):
    today=date.today()
    if day < today:
        url="https://archive-api.open-meteo.com/v1/archive"
        params={"latitude":lat,"longitude":lon,"start_date":day.isoformat(),"end_date":day.isoformat(),
                "hourly":"temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation,wind_speed_10m","timezone":"Asia/Seoul"}
        src="Open-Meteo 과거 기상 재분석자료(ERA5 계열)"
    else:
        url="https://api.open-meteo.com/v1/forecast"
        params={"latitude":lat,"longitude":lon,"hourly":"temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation,wind_speed_10m",
                "timezone":"Asia/Seoul","forecast_days":7}
        src="Open-Meteo 예보자료"
    res=requests.get(url,params=params,timeout=25); res.raise_for_status(); h=res.json()["hourly"]
    df=pd.DataFrame({"시각":pd.to_datetime(h["time"]),"외기온도(℃)":h["temperature_2m"],
        "수평면일사량(W/㎡)":h["shortwave_radiation"],"직달일사량(W/㎡)":h["direct_radiation"],
        "산란일사량(W/㎡)":h["diffuse_radiation"],"풍속(m/s)":np.array(h["wind_speed_10m"])/3.6})
    df=df[df["시각"].dt.date==day].copy()
    if df.empty: raise ValueError("선택한 날짜의 시간별 자료가 없습니다.")
    return df.reset_index(drop=True),src

def simulate(df,p,green_fraction,system):
    dt=3600.0; area=p["roof_area"]; green_area=area*green_fraction; non_green=area-green_area
    u=1/(p["rsi"]+sum(d/k for d,k in p["roof_layers"])+p["rso"])
    h_opaque=p["wall_area"]*p["wall_u"]+p["window_area"]*p["window_u"]
    h_vent=0.33*p["ach"]*p["volume"]; cap=p["capacity"]*1e6
    ti0=p["initial_indoor"]; tib=ti0; tig=ti0; rows=[]
    for _,r in df.iterrows():
        tout=float(r["외기온도(℃)"]); solar=max(0,float(r["수평면일사량(W/㎡)"])); wind=max(0,float(r["풍속(m/s)"]))
        hout=max(8,5.7+3.8*wind)
        tbase=tout+(p["base_abs"]*solar)/(hout+u)
        evap=(system["evap"] if p["irrigation"] else system["dry"])*system["eff"]
        tgreen=tout+max(0,system["alpha"]*solar-solar*evap)/(hout+u)
        qrb=area*u*(tbase-tib)
        qrg=non_green*u*(tbase-tig)+green_area*u*(tgreen-tig)
        qo_b=(h_opaque+h_vent)*(tout-tib); qo_g=(h_opaque+h_vent)*(tout-tig)
        tib+=(qrb+qo_b+p["gain"])/cap*dt; tig+=(qrg+qo_g+p["gain"])/cap*dt
        rows.append({"시각":r["시각"],"외기온도(℃)":tout,"기존 지붕 표면온도(℃)":tbase,
            "옥상녹화 표면온도(℃)":(non_green*tbase+green_area*tgreen)/area,
            "기존 지붕 실내온도(℃)":tib,"옥상녹화 실내온도(℃)":tig,
            "기존 지붕 지붕열유입(W)":qrb,"옥상녹화 지붕열유입(W)":qrg})
    out=pd.DataFrame(rows); out=out[(out["시각"].dt.hour>=p["start"])&(out["시각"].dt.hour<p["end"])].copy()
    return out,u,h_vent

def estimate_plan(df,p,fraction,system):
    sys=dict(system); sys["alpha"]=0.25
    out,u,hv=simulate(df,p,fraction,sys)
    if out.empty: return None
    surf=float(out["기존 지붕 표면온도(℃)"].mean()-out["옥상녹화 표면온도(℃)"].mean())
    indoor=float(out["기존 지붕 실내온도(℃)"].mean()-out["옥상녹화 실내온도(℃)"].mean())
    base=float(out["기존 지붕 지붕열유입(W)"].clip(lower=0).sum()/1000)
    green=float(out["옥상녹화 지붕열유입(W)"].clip(lower=0).sum()/1000)
    saved=max(0,base-green); area=p["roof_area"]*fraction; cost=area*system["cost"]
    return {"유형":system["name"],"녹지비율(%)":fraction*100,"녹화면적(㎡)":area,"기본 시스템하중(kgf/㎡)":system["load"],
        "총추정공사비(원)":cost,"평균표면온도저감(℃)":surf,"평균실내온도저감(℃)":indoor,"주간지붕열유입감소(kWh)":saved,
        "_result":out,"_u":u,"_hv":hv}

st.title("🌿 Green Cap")
st.subheader("노후 공공건축물 옥상녹화 열환경 분석 및 계획안 추천")
st.caption("노후 건축물의 옥상녹화 대안을 대상으로 연식별 추정값, 구조하중, 개략 공사비와 열환경 개선 효과를 함께 비교합니다.")
st.warning("중요: 연식만으로 실제 구조내력을 알 수 없습니다. 하중 추천은 계획 단계의 1차 선별이며, 시공 전 구조도면 확인과 구조기술자의 안전성 검토가 반드시 필요합니다.")

with st.sidebar:
    st.header("① 대상 건물")
    age_group=st.selectbox("건축연도 구분",["1990년대(1990~1999)","1990년 이전(건축연도 직접 입력)"])
    if age_group=="1990년 이전(건축연도 직접 입력)":
        built_year=st.number_input("건축연도 직접 입력",min_value=1900,max_value=1989,value=1985,step=1)
        if built_year >= 1980: age_defaults_key="1980년대(1980~1989)"
        elif built_year >= 1970: age_defaults_key="1970년대(1970~1979)"
        else: age_defaults_key="1969년 이전"
    else:
        built_year=st.number_input("건축연도 직접 입력",min_value=1990,max_value=1999,value=1995,step=1)
        age_defaults_key="1990년대(1990~1999)"
    city=st.selectbox("지역",list(LOCATIONS.keys()),index=0); lat0,lon0=LOCATIONS[city]
    lat=st.number_input("위도",value=float(lat0),format="%.4f"); lon=st.number_input("경도",value=float(lon0),format="%.4f")
    selected_date=st.date_input("분석 날짜",value=date(2025,8,15),min_value=date(1940,1,1),max_value=date.today()+timedelta(days=6))
    weather_mode=st.radio("기상자료",["자동 조회 후 직접 수정","직접 입력"],index=0)
    st.caption("자동 기상자료는 Open-Meteo 자료이며 기상청 ASOS 실측자료와 동일하지 않습니다.")
    st.divider(); st.header("② 건물 규모")
    roof_area=st.number_input("전체 지붕 면적(㎡)",20.0,10000.0,300.0,10.0)
    wall_area=st.number_input("외벽 면적(㎡)",20.0,10000.0,250.0,10.0)
    window_area=st.number_input("창 면적(㎡)",1.0,2000.0,45.0,1.0)
    volume=st.number_input("실내 체적(㎥)",50.0,50000.0,900.0,50.0)
    st.caption("아래 외피·설비 항목은 모르면 '모름'으로 두세요. 선택한 건축연도에 맞는 초기 추정값을 적용합니다.")
    st.divider(); st.header("③ 기존 건물 정보")
    d=AGE_DEFAULTS[age_defaults_key]
    def unknown_number(label,default,lo,hi,step,fmt=None):
        mode=st.selectbox(label,["모름(건축연도 기준 추정)","알고 있음 - 직접 입력"],key="mode_"+label)
        if mode.startswith("모름"):
            st.caption(f"적용 추정값: {default:g}")
            return float(default),True
        return float(st.number_input(label+" 직접 입력",min_value=float(lo),max_value=float(hi),value=float(default),step=float(step),key="value_"+label)),False
    wall_u,wu=unknown_number("외벽 열관류율 U (W/㎡K)",d["wall_u"],0.1,5,0.05)
    window_u,wnu=unknown_number("창 열관류율 U (W/㎡K)",d["window_u"],0.5,7,0.1)
    ach,au=unknown_number("환기회수 ACH (회/h)",d["ach"],0,10,0.1)
    capacity,cu=unknown_number("실내 유효 열용량 (MJ/K)",d["capacity"],1,500,1)
    initial_indoor=st.number_input("초기 실내온도(℃)",10.0,40.0,26.0,0.5)
    gain=st.number_input("주간 내부발열량(W)",0.0,20000.0,750.0,50.0,help="사람·조명·기기 등에서 발생하는 열의 합계입니다. 건축물 용도와 관계없이 알고 있는 값으로 조정하고, 모르면 기본 추정값을 사용하세요.")
    roof_unknown=st.selectbox("기존 지붕 구성",["모름(건축연도 기준 추정)","콘크리트 150mm + 단열재 100mm","콘크리트 180mm + 단열재 120mm","직접 입력"],index=0)
    if roof_unknown.startswith("모름"):
        roof_layers=d["roof_layers"]; st.caption("적용: "+d["roof_label"])
    elif roof_unknown.startswith("콘크리트 150"):
        roof_layers=[(0.15,1.6),(0.10,0.035)]
    elif roof_unknown.startswith("콘크리트 180"):
        roof_layers=[(0.18,1.6),(0.12,0.035)]
    else:
        dd=st.number_input("지붕층 두께(m)",0.01,1.0,0.20,0.01); kk=st.number_input("지붕층 열전도율(W/mK)",0.02,3.0,0.20,0.01); roof_layers=[(dd,kk)]
    st.divider(); st.header("④ 구조·예산 조건")
    load_mode=st.radio("옥상 추가 허용하중 자료",["모름(보수적 계획기준 적용)","구조검토 자료를 알고 있음"],index=0)
    if load_mode.startswith("구조"):
        allowable_load=st.number_input("녹화시스템에 배정 가능한 추가 고정하중(kgf/㎡)",20.0,600.0,120.0,10.0)
    else:
        allowable_load=120.0
        st.caption("실제 허용하중이 아닙니다. 경량형 검토를 우선하기 위한 참고 상한(약 120 kgf/㎡)입니다.")
    ponding_depth=st.number_input("배수 불량 시 추가 물고임 깊이(mm)",0,200,30,5,help="물 1mm는 약 1kgf/㎡입니다. 제조사 시스템 중량에 포함되지 않은 별도 지붕 물고임만 입력하세요. 토양 포화중량을 다시 더하지 않습니다.")
    ponding_load=float(ponding_depth)  # 1 mm water depth ≈ 1 kg/m² ≈ 1 kgf/m²
    st.caption(f"배수 불량 시 별도 물고임 추가하중: {ponding_load:.0f} kgf/㎡. 토양층은 포화중량 기준의 시스템 하중을 사용한다는 전제입니다.")
    budget_mode=st.radio("공사 예산",["미정(유형별 단가로 비교)","예산 직접 입력"],index=0)
    budget=st.number_input("총 공사 예산(만원)",100.0,100000.0,3000.0,100.0)*10000 if budget_mode.startswith("예산") else None
    cost_light=st.number_input("경량형 단가(원/㎡)",50000,1000000,219000,10000)
    cost_mix=st.number_input("혼합형 단가(원/㎡)",50000,1500000,280000,10000)
    cost_heavy=st.number_input("중량형 단가(원/㎡)",50000,2000000,380000,10000)
    st.caption("단가는 개략 비교용 가정값이며 현장 여건·방수보수·양중·설계·구조보강 비용에 따라 크게 달라집니다.")
    st.divider(); st.header("⑤ 옥상녹화 조건")
    base_abs=st.slider("기존 지붕 태양복사 흡수율",0.1,0.98,0.90,0.01)
    irrigation=st.checkbox("관수 계획 있음",value=True)
    start=st.slider("주간 이용 시작 시각",6,12,8); end=st.slider("주간 이용 종료 시각",13,22,18)

p={"roof_area":roof_area,"wall_area":wall_area,"window_area":window_area,"volume":volume,"wall_u":wall_u,"window_u":window_u,
   "ach":ach,"capacity":capacity,"initial_indoor":initial_indoor,"gain":gain,"roof_layers":roof_layers,"rsi":0.10,"rso":0.04,
   "base_abs":base_abs,"irrigation":irrigation,"start":start,"end":end}

st.subheader("기상자료")
weather=None; weather_source="사용자 직접 입력"
if weather_mode=="자동 조회 후 직접 수정":
    try:
        with st.spinner("시간별 기상자료를 불러오는 중입니다..."):
            weather,weather_source=get_weather(lat,lon,selected_date)
        st.success("기상자료 조회 완료: "+weather_source)
    except Exception as e: st.warning(f"자동 조회 실패: {e}. 예시자료를 표시하므로 직접 수정하거나 날짜를 바꿔 주세요.")
if weather is None:
    hours=pd.date_range(f"{selected_date} 00:00",periods=24,freq="h")
    temps=[24,24,23,23,22,22,23,25,27,29,31,32,33,34,34,33,32,31,29,28,27,26,25,24]
    solar=[0,0,0,0,0,0,20,100,250,420,600,720,800,760,650,480,280,100,10,0,0,0,0,0]
    weather=pd.DataFrame({"시각":hours,"외기온도(℃)":temps,"수평면일사량(W/㎡)":solar,"직달일사량(W/㎡)":np.array(solar)*.7,"산란일사량(W/㎡)":np.array(solar)*.3,"풍속(m/s)":[1.5]*24})
    st.caption("초기 표는 테스트용 예시이며 실측 기상자료가 아닙니다.")
edited=st.data_editor(weather,use_container_width=True,num_rows="fixed",column_config={
    "시각":st.column_config.DatetimeColumn("시각",disabled=True,format="MM-DD HH:mm"),
    "외기온도(℃)":st.column_config.NumberColumn("외기온도(℃)",format="%.1f"),
    "수평면일사량(W/㎡)":st.column_config.NumberColumn("수평면 일사량(W/㎡)",min_value=0),
    "직달일사량(W/㎡)":st.column_config.NumberColumn("직달 일사량(W/㎡)",min_value=0),
    "산란일사량(W/㎡)":st.column_config.NumberColumn("산란 일사량(W/㎡)",min_value=0),
    "풍속(m/s)":st.column_config.NumberColumn("풍속(m/s)",min_value=0)},key="weather_edit")

st.divider(); st.header("옥상녹화 최적 계획안 찾기")
st.write("녹지비율 20~100%와 경량형·혼합형·중량형을 조합해 열환경 개선, 구조하중, 개략 공사비를 비교합니다.")
if st.button("🌱 Green Cap 추천 분석 실행",type="primary",use_container_width=True):
    if end<=start: st.error("이용 종료 시각은 시작 시각보다 늦어야 합니다.")
    elif edited[["외기온도(℃)","수평면일사량(W/㎡)","풍속(m/s)"]].isna().any().any(): st.error("기상자료의 빈칸을 채워 주세요.")
    else:
        systems=[]
        for name,s in SYSTEMS.items():
            ss=dict(s); ss["name"]=name; ss["cost"]={"경량형":cost_light,"혼합형":cost_mix,"중량형":cost_heavy}[name]
            systems.append(ss)
        rows=[]
        for ss in systems:
            for frac in [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]:
                x=estimate_plan(edited,p,frac,ss)
                if x:
                    x["추가 물고임 하중(kgf/㎡)"]=ponding_load
                    x["총 예비하중(kgf/㎡)"]=ss["load"]+ponding_load
                    x["구조하중검토"]="구조자료 확인 필요(안전판정 불가)" if load_mode.startswith("모름") else ("입력 허용하중 이내(예비검토)" if x["총 예비하중(kgf/㎡)"]<=allowable_load else "입력 허용하중 초과")
                    x["예산검토"]="예산 미정" if budget is None else ("예산 이내" if x["총추정공사비(원)"]<=budget else "예산 초과")
                    rows.append(x)
        candidates=pd.DataFrame(rows)
        # 모르는 구조하중은 경량형만 추천 후보로 두되, 안전 적합 판정은 하지 않는다.
        if load_mode.startswith("모름"):
            pool=candidates[candidates["유형"]=="경량형"].copy()
        else:
            pool=candidates[candidates["총 예비하중(kgf/㎡)"]<=allowable_load].copy()
        if budget is not None: pool=pool[pool["총추정공사비(원)"]<=budget]
        if pool.empty:
            st.warning("입력한 허용하중과 물고임 조건을 동시에 만족하는 녹화 유형이 없습니다. 추천을 강행하지 않습니다. 물고임 조건·녹화시스템을 재검토하거나 구조전문가 검토가 필요합니다.")
            pool=candidates.iloc[0:0].copy()
        # 점수는 표면/실내온도 개선과 열유입 감소에 가중치를 주고, 비용을 완만히 감점
        pool["추천점수"]=(pool["평균표면온도저감(℃)"].clip(lower=0)*0.45 + pool["평균실내온도저감(℃)"].clip(lower=0)*1.5 + pool["주간지붕열유입감소(kWh)"].clip(lower=0)*0.02) / (1+pool["총추정공사비(원)"]/max(1,roof_area*300000))
        pool=pool.sort_values("추천점수",ascending=False)
        # 서로 다른 대안으로 보여주기 위해 상위 2개(가능하면 서로 다른 비율)
        chosen=[]
        for _,rr in pool.iterrows():
            if not chosen or all(abs(rr["녹지비율(%)"]-z["녹지비율(%)"])>=9 or rr["유형"]!=z["유형"] for z in chosen): chosen.append(rr)
            if len(chosen)==2: break
        if len(chosen)<2 and len(pool)>1: chosen.append(pool.iloc[1])
        st.session_state["gc_candidates"]=candidates; st.session_state["gc_chosen"]=chosen; st.session_state["gc_weather"]=edited.copy()
        st.session_state["gc_p"]=p; st.session_state["gc_age"]=(built_year,age_defaults_key); st.session_state["gc_unknown"]=[x for x,b in [("외벽 U값",wu),("창 U값",wnu),("환기회수",au),("실내 열용량",cu)] if b]
        st.session_state["gc_source"]=weather_source; st.session_state["gc_load_unknown"]=load_mode.startswith("모름")

if "gc_chosen" in st.session_state:
    chosen=st.session_state["gc_chosen"]; candidates=st.session_state["gc_candidates"]
    st.header("Green Cap 추천 결과")
    yr,ag=st.session_state["gc_age"]
    st.caption(f"대상 건물: {yr}년 준공 · {ag} · {city} | 기상자료: {st.session_state['gc_source']}")
    if st.session_state["gc_unknown"]:
        st.info("모름으로 선택한 항목에는 연식별 추정값을 적용했습니다: "+", ".join(st.session_state["gc_unknown"]))
    if st.session_state["gc_load_unknown"]:
        st.warning("구조 허용하중을 모르는 상태이므로 경량형의 예비 대안만 제시합니다. 포화상태 시스템 참고하중과 별도 물고임 하중을 합산했지만 구조안전 또는 시공 가능 판정은 아닙니다.")
    if not chosen:
        st.error("입력한 구조 허용하중·물고임 조건·예산을 만족하는 추천안이 없습니다. 조건을 조정하거나 구조전문가 검토를 진행해 주세요.")
        st.stop()
    cols=st.columns(len(chosen))
    for i,rr in enumerate(chosen):
        with cols[i]:
            st.subheader(f"추천 {i+1}안 · {rr['유형']}")
            st.metric("옥상 녹지 비율",f"{rr['녹지비율(%)']:.0f}%")
            st.metric("예상 평균 표면온도 저감",f"{rr['평균표면온도저감(℃)']:.2f} ℃")
            st.metric("예상 평균 실내온도 저감",f"{rr['평균실내온도저감(℃)']:.2f} ℃")
            st.metric("개략 공사비",f"{rr['총추정공사비(원)']/10000:,.0f} 만원")
            st.write(f"녹화면적: {rr['녹화면적(㎡)']:.1f}㎡")
            st.write(f"포화상태 기준 시스템 참고하중: {rr['기본 시스템하중(kgf/㎡)']:.0f} kgf/㎡")
            st.write(f"배수 불량 물고임 추가하중: {rr['추가 물고임 하중(kgf/㎡)']:.0f} kgf/㎡")
            st.write(f"총 예비하중: {rr['총 예비하중(kgf/㎡)']:.0f} kgf/㎡")
            st.write(f"구조 검토: {rr['구조하중검토']}")
            st.write(f"예산 검토: {rr['예산검토']}")
    st.subheader("최종 열환경 비교: 기존 건물 vs 최적안 1안·2안")
    st.caption("동일한 기상자료와 건물 입력조건에서 기존 지붕과 추천안의 주간 평균·누적 결과를 비교합니다.")
    final_rows=[]
    baseline_added=False
    for i,rr in enumerate(chosen):
        sys=dict(SYSTEMS[rr["유형"]]); sys["alpha"]=0.25
        result,uu,hv=simulate(st.session_state["gc_weather"],st.session_state["gc_p"],rr["녹지비율(%)"]/100,sys)
        if not baseline_added:
            final_rows.append({"비교 대상":"기존 건물", "평균 실내온도(℃)":result["기존 지붕 실내온도(℃)"].mean(),
                "평균 지붕 표면온도(℃)":result["기존 지붕 표면온도(℃)"].mean(),
                "주간 지붕 열유입(kWh)":result["기존 지붕 지붕열유입(W)"].clip(lower=0).sum()/1000})
            baseline_added=True
        final_rows.append({"비교 대상":f"최적안 {i+1}안 · {rr['유형']} · {rr['녹지비율(%)']:.0f}%",
            "평균 실내온도(℃)":result["옥상녹화 실내온도(℃)"].mean(),
            "평균 지붕 표면온도(℃)":result["옥상녹화 표면온도(℃)"].mean(),
            "주간 지붕 열유입(kWh)":result["옥상녹화 지붕열유입(W)"].clip(lower=0).sum()/1000})
    final_compare=pd.DataFrame(final_rows)
    final_metric=st.selectbox("최종 그래프 항목",["평균 실내온도(℃)","평균 지붕 표면온도(℃)","주간 지붕 열유입(kWh)"],key="final_graph_metric")
    st.plotly_chart(px.bar(final_compare,x="비교 대상",y=final_metric,color="비교 대상",text_auto=".2f",
        title=f"기존 건물과 최적안의 {final_metric} 비교"),use_container_width=True)
    st.dataframe(final_compare.round(2),use_container_width=True)
    st.download_button("기존 건물·최적안 1안·2안 최종 비교표 CSV 다운로드",final_compare.to_csv(index=False).encode("utf-8-sig"),file_name="GreenCap_기존건물_최적안_최종비교.csv",mime="text/csv")

    st.subheader("추천안의 구조·비용 비교")
    compare=pd.DataFrame([{k:r[k] for k in ["유형","녹지비율(%)","평균표면온도저감(℃)","평균실내온도저감(℃)","기본 시스템하중(kgf/㎡)","추가 물고임 하중(kgf/㎡)","총 예비하중(kgf/㎡)","총추정공사비(원)"]} for r in chosen])
    metric=st.selectbox("추천안 비교 항목",["평균표면온도저감(℃)","평균실내온도저감(℃)","총 예비하중(kgf/㎡)","총추정공사비(원)","녹지비율(%)"],key="plan_graph_metric")
    st.plotly_chart(px.bar(compare,x="유형",y=metric,color="녹지비율(%)",text_auto=".2s",title="최적안 1안·2안 비교"),use_container_width=True)
    st.dataframe(compare.rename(columns={"유형":"녹화 유형"}).round(2),use_container_width=True)
    st.subheader("추천안별 시간별 열환경 비교")
    tabs=st.tabs([f"추천 {i+1}안" for i in range(len(chosen))])
    for i,tab in enumerate(tabs):
        with tab:
            rr=chosen[i]; sys=dict(SYSTEMS[rr["유형"]]); sys["alpha"]=0.25
            result,uu,hv=simulate(st.session_state["gc_weather"],st.session_state["gc_p"],rr["녹지비율(%)"]/100,sys)
            long=result.melt(id_vars="시각",value_vars=["기존 지붕 실내온도(℃)","옥상녹화 실내온도(℃)"],var_name="조건",value_name="실내온도(℃)")
            st.plotly_chart(px.line(long,x="시각",y="실내온도(℃)",color="조건",markers=True,title="기존 지붕과 추천안의 주간 실내온도"),use_container_width=True)
            st.download_button(f"추천 {i+1}안 시간별 자료 CSV 다운로드",result.to_csv(index=False).encode("utf-8-sig"),file_name=f"GreenCap_추천{i+1}안_시간별자료.csv",mime="text/csv",key=f"dl_{i}")
    st.subheader("추천 결과 해석 및 필수 확인")
    st.markdown("""
- 추천점수는 이 앱의 간이 열환경 모델에서 계산한 표면온도·실내온도 저감 및 열유입 감소를 개략 공사비로 보정한 **비교용 점수**입니다. 법정 최적화 기준이나 성능 보증값이 아닙니다.
- 시스템 하중은 포화상태의 토양을 포함하는 유형별 참고 시스템 하중으로 가정했습니다. 여기에 사용자가 입력한 배수 불량 시 별도 물고임 깊이(1mm≈1kgf/㎡)를 추가했습니다. 제조사 중량에 물고임/저류수가 이미 포함된 경우 중복 입력하지 않아야 합니다. 적설, 유지관리·이용자 활하중, 기존 옥상층, 국부 집중하중과 구조부식·균열 등은 별도 구조검토가 필요합니다.
- 구조하중 자료를 모름으로 둔 경우 경량형 후보를 우선 보여주지만, 이는 구조안전 확인이나 시공 가능 판정이 아닙니다. 구조도면·건축물대장 확인과 구조기술자 검토 후 확정해야 합니다.
- 개략 공사비는 녹화면적×입력 단가입니다. 방수층 보수, 배수·관수설비, 난간·안전시설, 양중, 설계·감리, 구조보강, 부가세·유지관리비가 제외될 수 있습니다.
- 1990년대 이전의 열관류율·환기회수·열용량은 연식만으로 실제 값을 알 수 없으므로 초기 추정값입니다. 도면·현장조사 자료가 있으면 직접 입력으로 교체하세요.
""")
    st.download_button("추천안 비교표 CSV 다운로드",compare.to_csv(index=False).encode("utf-8-sig"),file_name="GreenCap_추천안_비교.csv",mime="text/csv")

with st.expander("계산 방법·추정값·자료 출처"):
    st.markdown("""
**열환경 계산(기존 교육용 모델 유지)**
- 층별 열저항: `Rᵢ = dᵢ / λᵢ`, 전체 열저항 `Rtotal = Rsi + ΣRᵢ + Rso`, 열관류율 `U = 1/Rtotal`
- 환기 열손실계수: `Hvent = 0.33 × ACH × V`
- 일사흡수·외부대류의 간이 표면 열수지와 실내 1R1C 과도 열전달을 이용해 기존 지붕과 녹화지붕을 비교합니다.
- 토양층의 수분 이동·실제 열용량·식생 생리 모델은 계산하지 않습니다. 증발산 효과는 간이 계수로 근사합니다.

**연식별 기본값**
연식별 외벽·창 U값, ACH, 실내 유효 열용량 및 지붕 구성은 공개된 개별 건물 조사값이 아니라, 미입력 시 분석을 진행하기 위해 설정한 교육용 시나리오 값입니다. 보고서에는 반드시 '연식 기반 추정값'으로 표기해야 합니다.

**옥상녹화 하중 유형 참고**
KDS 34 70 46은 토양층에 포화상태 중량을 적용하고, 저수용 배수판의 저장수 하중을 추가하도록 규정합니다. 유형별 약 120/200/300 kgf/㎡는 초기 비교용 참고 시스템 하중으로 두었습니다. 물고임 추가값은 별도 입력하며, 실제 시스템의 포화중량·저류수 포함 여부를 제조사 자료로 확인해야 합니다.

**공사비**
경량형 219,000원/㎡는 국내 옥상녹화 유형 평균 공사비 약 219,000원/㎡를 참고한 시작값입니다. 혼합형·중량형 단가는 편집 가능한 예시 가정이며 실제 견적이 아닙니다.
""")
    st.markdown("- [국가건설기준센터 KDS 34 70 46](https://www.kcsc.re.kr/standardCode/viewer/KDS%2034%2070%2046%3A2024-12-10)\n- [국내 옥상녹화 시장·공사비 동향 자료(CODIL)](https://www.codil.or.kr/filebank/original/EC/OTKCEC240693/OTKCEC240693.pdf)\n- [서울시 옥상녹화 지원사업 안내](https://news.seoul.go.kr/env/archives/3763)")

st.caption("Green Cap · 기상자료: Open-Meteo · 교육 및 초기기획용 의사결정 보조 도구")
