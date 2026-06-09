import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import os

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Global Tourism Strategic Intelligence", layout="wide")
CHART_THEME = "plotly_white"

# --- 2. ROBUST DATA ENGINE ---
@st.cache_data
def load_and_preprocess():
    local_path = r'D:\tourism-trend-analysis\backend\world_tourism_economy_data.csv'
    relative_path = os.path.join('backend', 'world_tourism_economy_data.csv')
    root_path = 'world_tourism_economy_data.csv'
    
    if os.path.exists(local_path):
        path = local_path
    elif os.path.exists(relative_path):
        path = relative_path
    elif os.path.exists(root_path):
        path = root_path
    else:
        return None
    
    df = pd.read_csv(path)
    regions = ['World', 'income', 'total', 'OECD', 'Europe', 'Asia', 'Africa', 'America', 'Union', 'Small states']
    df_clean = df[~df['country'].str.contains('|'.join(regions), case=False, na=False)].copy()
    
    df_clean['receipts_per_arrival'] = df_clean['tourism_receipts'] / df_clean['tourism_arrivals']
    df_clean['tourism_gdp_ratio'] = (df_clean['tourism_receipts'] / df_clean['gdp']) * 100
    return df_clean

df = load_and_preprocess()

if df is None:
    st.error("🚨 Data Asset Missing! Could not find 'world_tourism_economy_data.csv'.")
    st.info("Please verify your backend file path mapping.")
    st.stop()

# --- 3. SIDEBAR CONTROLS ---
st.sidebar.title("Strategic Controls")
all_years = sorted(df['year'].unique())
default_year = 2025 if 2025 in all_years else max(all_years) if all_years else None
selected_year = st.sidebar.select_slider("Analysis Year", options=all_years, value=default_year)

comp_countries = st.sidebar.multiselect(
    "Compare Countries", 
    sorted(df['country'].unique()), 
    default=[c for c in ["France", "United States", "Japan"] if c in df['country'].unique()]
)

# --- 4. KPI CARDS ---
st.title("🌍 Global Tourism Strategic Intelligence")
year_data = df[df['year'] == selected_year]
prev_year_data = df[df['year'] == selected_year - 1]

k1, k2, k3, k4 = st.columns(4)
with k1:
    curr = year_data['tourism_arrivals'].sum()
    prev = prev_year_data['tourism_arrivals'].sum()
    delta = f"{((curr - prev) / prev) * 100:.1f}%" if prev > 0 else None
    st.metric("Global Arrivals", f"{curr / 1e6:.1f}M", delta)
with k2:
    curr_r = year_data['tourism_receipts'].sum()
    st.metric("Global Revenue", f"${curr_r / 1e9:.1f}B")
with k3:
    avg_spend = year_data['receipts_per_arrival'].mean()
    st.metric("Avg Spend/Visitor", f"${avg_spend:,.0f}" if not np.isnan(avg_spend) else "$0")
with k4:
    volatility = df.groupby('country')['tourism_arrivals'].std().mean() / 1e6
    st.metric("Volatility Index", f"{volatility:.2f}" if not np.isnan(volatility) else "0.00")

# --- 5. INTERACTIVE ANALYTICS TABS ---
t1, t2, t3, t4, t5 = st.tabs(["🗺️ Geospatial", "📊 Dynamics", "⚖️ Comparison", "📈 Economics", "🔮 AI Forecast"])

with t1:
    st.subheader("International Tourism Intensity Mapping")
    if 'country_code' in year_data.columns:
        fig_map = px.choropleth(year_data, locations="country_code", color="tourism_arrivals",
                                hover_name="country", color_continuous_scale="Viridis", template=CHART_THEME)
        st.plotly_chart(fig_map, use_container_width=True)

with t2:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Market Composition (Treemap)")
        top_25 = year_data.nlargest(25, 'tourism_arrivals')
        if not top_25.empty:
            fig_tree = px.treemap(top_25, path=['country'], values='tourism_arrivals', 
                                 color='tourism_receipts', color_continuous_scale='RdYlGn', 
                                 template=CHART_THEME)
            st.plotly_chart(fig_tree, use_container_width=True)
    with col2:
        st.subheader("Arrivals Share (Pie)")
        top_10 = year_data.nlargest(10, 'tourism_arrivals')
        if not top_10.empty:
            fig_pie = px.pie(top_10, values='tourism_arrivals', names='country', hole=0.4, template=CHART_THEME)
            st.plotly_chart(fig_pie, use_container_width=True)

with t3:
    st.subheader("Side-by-Side Performance Analysis")
    if comp_countries:
        comp_df = df[df['country'].isin(comp_countries)]
        fig_comp = px.line(comp_df, x='year', y='tourism_arrivals', color='country',
                          title="Historical Arrivals Trend", markers=True, template=CHART_THEME)
        st.plotly_chart(fig_comp, use_container_width=True)
        
        st.markdown("### 📊 Metric Benchmarking (Normalized)")
        bench_metrics = [m for m in ['tourism_arrivals', 'tourism_receipts', 'gdp', 'inflation'] if m in df.columns]
        fig_radar = go.Figure()
        for country in comp_countries:
            c_year_data = year_data[year_data['country'] == country]
            if not c_year_data.empty and bench_metrics:
                country_vals = c_year_data[bench_metrics].values.flatten()
                max_vals = df[bench_metrics].max().values
                max_vals = np.where(max_vals == 0, 1, max_vals) 
                norm_vals = np.nan_to_num(country_vals / max_vals)
                fig_radar.add_trace(go.Scatterpolar(r=norm_vals, theta=bench_metrics, fill='toself', name=country))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True, template=CHART_THEME)
        st.plotly_chart(fig_radar, use_container_width=True)

with t4:
    st.subheader("Economic Correlation Analysis")
    bubble_df = year_data.dropna(subset=['gdp', 'tourism_receipts', 'tourism_arrivals'])
    if len(bubble_df) > 1:
        r, p = stats.pearsonr(bubble_df['gdp'], bubble_df['tourism_receipts'])
        st.write(f"**Pearson Correlation:** {r:.2f} | **Significance (p):** {p:.4f}")
        fig_bubble = px.scatter(bubble_df, x="gdp", y="tourism_receipts", size="tourism_arrivals", 
                                color="country", hover_name="country", log_x=True, trendline="ols", template=CHART_THEME)
        st.plotly_chart(fig_bubble, use_container_width=True)

with t5:
    st.subheader("🔮 Predictive Intelligence")
    target = st.selectbox("Select Forecast Market", sorted(df['country'].unique()))
    c_df = df[df['country'] == target].dropna(subset=['tourism_arrivals']).sort_values('year')
    if len(c_df) > 5:
        poly = np.poly1d(np.polyfit(c_df['year'], c_df['tourism_arrivals'], 2))
        future = np.arange(max(all_years) + 1, 2031)
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=c_df['year'], y=c_df['tourism_arrivals'], name="History", mode='lines+markers'))
        fig_f.add_trace(go.Scatter(x=future, y=poly(future), name="AI Projection", line=dict(dash='dash', color='red')))
        fig_f.update_layout(title=f"7-Year Strategic Forecast: {target}", template=CHART_THEME)
        st.plotly_chart(fig_f, use_container_width=True)
        st.success(f"Estimated 2030 Arrivals for {target}: **{poly(2030) / 1e6:.2f} Million**")
