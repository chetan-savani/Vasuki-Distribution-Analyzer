import streamlit as st
import pandas as pd
import numpy as np
from distribution_analyzer import DistributionAnalyzer
from ai_explainer import AIExplainer
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import io
from datetime import datetime
from pathlib import Path
from batch_analyzer import BatchAnalyzer
from comparison_visualizer import ComparisonVisualizer
from excel_exporter import ExcelExporter

# Check if report generator is available
REPORT_AVAILABLE = False
try:
    from report_generator import ReportGenerator
    REPORT_AVAILABLE = True
    print("✅ Report Generator: Available")
except ImportError as e:
    print(f"❌ Report Generator: NOT available - {e}")
    print("💡 Install with: pip install python-docx")

st.set_page_config(page_title="Vasuki", page_icon="🐍", layout="wide")

# ========== SESSION STATE INITIALIZATION ==========
# Single column mode
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
if 'data' not in st.session_state:
    st.session_state.data = None
if 'best' not in st.session_state:
    st.session_state.best = None
if 'score' not in st.session_state:
    st.session_state.score = None
if 'all_results' not in st.session_state:
    st.session_state.all_results = None
if 'categories' not in st.session_state:
    st.session_state.categories = None
if 'explanation' not in st.session_state:
    st.session_state.explanation = None
if 'selected_col' not in st.session_state:
    st.session_state.selected_col = None

# ========== NEW: BATCH MODE SESSION STATE ==========
if 'batch_mode' not in st.session_state:
    st.session_state.batch_mode = False
if 'batch_analysis_done' not in st.session_state:
    st.session_state.batch_analysis_done = False
if 'batch_results' not in st.session_state:
    st.session_state.batch_results = None
if 'batch_analyzer' not in st.session_state:
    st.session_state.batch_analyzer = None
if 'batch_selected_cols' not in st.session_state:
    st.session_state.batch_selected_cols = []

# Initialize AI Explainer
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_AI = bool(OPENAI_API_KEY)
ai_explainer = AIExplainer(use_openai=USE_AI, api_key=OPENAI_API_KEY)

# ========== REPORT SAVE LOCATION SETUP ==========
REPORT_FOLDER = Path("D:/vasuki_analyzer/Generated report")

def ensure_report_folder():
    """Create report folder if it doesn't exist"""
    try:
        REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
        return True
    except Exception as e:
        st.error(f"Cannot create folder: {e}")
        return False

def get_next_report_number():
    """Get next sequential report number"""
    if not REPORT_FOLDER.exists():
        return 1
    
    existing_reports = list(REPORT_FOLDER.glob("report*.docx"))
    if not existing_reports:
        return 1
    
    numbers = []
    for report in existing_reports:
        try:
            num = int(report.stem.replace("report", ""))
            numbers.append(num)
        except:
            continue
    
    return max(numbers) + 1 if numbers else 1

# Enhanced CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.main { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
.block-container { background: white; border-radius: 24px; padding: 2.5rem; margin-top: 2rem; box-shadow: 0 25px 80px rgba(0,0,0,0.25); }
.hero-header { font-size: 4rem; font-weight: 900; text-align: center; background: linear-gradient(135deg, #667eea, #764ba2); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }
.hero-subtitle { font-size: 1.5rem; text-align: center; color: #64748b; margin-bottom: 2rem; }
.winner-card { background: linear-gradient(135deg, #ffecd2, #fcb69f); padding: 3rem; border-radius: 24px; text-align: center; box-shadow: 0 20px 60px rgba(252,182,159,0.5); margin: 2rem 0; }
.winner-title { font-size: 3rem; font-weight: 900; color: #be123c; }
.section-header { font-size: 2rem; font-weight: 800; color: #667eea; margin-top: 2rem; border-bottom: 4px solid #667eea; padding-bottom: 0.75rem; }
.ai-explanation { background: linear-gradient(135deg, #e0f7fa, #e1bee7); padding: 2rem; border-radius: 16px; margin: 2rem 0; border-left: 5px solid #667eea; }
.report-card { background: linear-gradient(135deg, #a8edea, #fed6e3); padding: 2rem; border-radius: 16px; text-align: center; margin: 2rem 0; }
.batch-card { background: linear-gradient(135deg, #ffeaa7, #fdcb6e); padding: 2rem; border-radius: 16px; margin: 2rem 0; border-left: 5px solid #e17055; }
.mode-selector { background: #f8f9fa; padding: 1.5rem; border-radius: 12px; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="hero-header">🐍 VASUKI</h1>', unsafe_allow_html=True)
subtitle = "Advanced Distribution Analyzer | 📊 15 Distributions"
if ai_explainer.enabled:
    subtitle += " | AI-Powered ✨"
subtitle += " | 🔄 Batch Mode Available"
st.markdown(f'<p class="hero-subtitle">{subtitle}</p>', unsafe_allow_html=True)

def create_enhanced_viz(data, dist_info, col_name):
    """4-panel enhanced visualization"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('📊 Distribution Fit', '📈 Q-Q Plot', '📉 CDF Comparison', '🎯 PDF/PMF'),
        vertical_spacing=0.12, horizontal_spacing=0.10
    )
    
    # Panel 1: Histogram with fit
    hist_vals, bins = np.histogram(data, bins=40, density=True)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    fig.add_trace(go.Bar(x=bin_centers, y=hist_vals, name='Data', 
                         marker=dict(color='rgba(79,172,254,0.6)')), row=1, col=1)
    
    x_range = np.linspace(data.min(), data.max(), 500)
    if dist_info['type'] == 'discrete':
        uniq = np.unique(data)[:100]
        y_fit = [dist_info['pmf'](v) for v in uniq]
        fig.add_trace(go.Scatter(x=uniq, y=y_fit, mode='lines+markers', name='Fit',
                                line=dict(color='#fa709a', width=4)), row=1, col=1)
    else:
        y_fit = dist_info['pdf'](x_range)
        fig.add_trace(go.Scatter(x=x_range, y=y_fit, mode='lines', name='Fit',
                                line=dict(color='#fa709a', width=4)), row=1, col=1)
    
    # Panel 2: Q-Q Plot
    sorted_data = np.sort(data)
    n = len(sorted_data)
    theoretical = np.linspace(data.min(), data.max(), n)
    fig.add_trace(go.Scatter(x=theoretical, y=sorted_data, mode='markers',
                            marker=dict(color='#4facfe', size=4), name='Q-Q'), row=1, col=2)
    fig.add_trace(go.Scatter(x=[data.min(), data.max()], y=[data.min(), data.max()],
                            mode='lines', line=dict(color='#fa709a', dash='dash'), 
                            name='Perfect'), row=1, col=2)
    
    # Panel 3: CDF
    emp_cdf = np.arange(1, n+1) / n
    fig.add_trace(go.Scatter(x=sorted_data, y=emp_cdf, mode='lines',
                            line=dict(color='#43e97b', width=3), name='Empirical'), row=2, col=1)
    if 'cdf' in dist_info:
        theo_cdf = dist_info['cdf'](x_range)
        fig.add_trace(go.Scatter(x=x_range, y=theo_cdf, mode='lines',
                                line=dict(color='#fa709a', width=3, dash='dot'), 
                                name='Theoretical'), row=2, col=1)
    
    # Panel 4: PDF/PMF detail
    if dist_info['type'] == 'discrete':
        uniq = np.unique(data)
        obs_freq = [np.sum(data==v)/len(data) for v in uniq]
        fig.add_trace(go.Bar(x=uniq, y=obs_freq, name='Observed',
                            marker=dict(color='rgba(79,172,254,0.6)')), row=2, col=2)
        if len(uniq) <= 100:
            exp_freq = [dist_info['pmf'](v) for v in uniq]
            fig.add_trace(go.Scatter(x=uniq, y=exp_freq, mode='lines+markers',
                                    line=dict(color='#fa709a', width=3), name='Expected'), row=2, col=2)
    else:
        y_pdf = dist_info['pdf'](x_range)
        fig.add_trace(go.Scatter(x=x_range, y=y_pdf, mode='lines', fill='tozeroy',
                                line=dict(color='#fa709a', width=4), 
                                fillcolor='rgba(250,112,154,0.2)', name='PDF'), row=2, col=2)
    
    fig.update_layout(height=900, template='plotly_white', showlegend=True,
                     font=dict(family='Inter', size=11))
    fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0')
    fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
    return fig

def create_comparison_chart(results):
    """Top 10 comparison bar chart"""
    top_10 = results[:10]
    colors = ['#fa709a' if i==0 else '#667eea' if i<3 else '#94a3b8' for i in range(len(top_10))]
    
    fig = go.Figure(go.Bar(
        x=[d['score'] for d in top_10],
        y=[d['name'] for d in top_10],
        orientation='h',
        marker=dict(color=colors, line=dict(color='white', width=2)),
        text=[f"{d['score']:.4f}" for d in top_10],
        textposition='outside'
    ))
    
    fig.update_layout(
        title='🏆 Top 10 Best Fitting Distributions',
        xaxis_title='Fit Score', height=500, template='plotly_white',
        font=dict(family='Inter', size=12)
    )
    return fig

# Sidebar
with st.sidebar:
    st.markdown("## 📊 Distribution Library")
    st.caption("🎲 **Discrete (7)**: Bernoulli, Binomial, Poisson, Geometric, Negative Binomial, Hypergeometric, Discrete Uniform")
    st.caption("📈 **Continuous (8)**: Normal, Uniform, Exponential, Gamma, Beta, Log-Normal, Weibull, Logistic")
    
    st.markdown("---")
    if ai_explainer.enabled:
        st.success("✨ AI Explanations: **Enabled**")
    else:
        st.info("💡 **Tip**: Add OpenAI API key to `.env` for AI-powered explanations")
    
    st.markdown("---")
    if REPORT_AVAILABLE:
        st.success("📄 Word Reports: **Enabled**")
        if ensure_report_folder():
            st.info(f"📁 Save to: `{REPORT_FOLDER}`")
    else:
        st.error("📄 Word Reports: **Disabled**")
        st.caption("Run: `pip install python-docx`")
    
    st.markdown("---")
    st.markdown("### 🔧 Debug Tools")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Clear Cache", use_container_width=True):
            st.cache_data.clear()
            st.session_state.clear()
            st.success("Cache cleared!")
            st.rerun()
    with col2:
        if st.button("🔄 Restart", use_container_width=True):
            st.session_state.clear()
            st.rerun()

# Upload
st.markdown('<h2 class="section-header">📤 Upload Data</h2>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("CSV or Excel", type=['csv', 'xlsx', 'xls'])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
        st.success(f"✅ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            st.error("⚠️ No numerical columns found!")
        else:
            # ========== NEW: MODE SELECTOR ==========
            st.markdown('<h2 class="section-header">🎯 Analysis Mode</h2>', unsafe_allow_html=True)
            
            mode_col1, mode_col2 = st.columns(2)
            
            with mode_col1:
                if st.button("📊 Single Column Analysis", use_container_width=True, 
                           type="primary" if not st.session_state.batch_mode else "secondary"):
                    st.session_state.batch_mode = False
                    st.session_state.batch_analysis_done = False
                    st.rerun()
            
            with mode_col2:
                if st.button("🔄 Batch Mode (Multiple Columns)", use_container_width=True,
                           type="primary" if st.session_state.batch_mode else "secondary"):
                    st.session_state.batch_mode = True
                    st.session_state.analysis_done = False
                    st.rerun()
            
            # ========== SINGLE COLUMN MODE ==========
            if not st.session_state.batch_mode:
                st.markdown('<h2 class="section-header">🎯 Select & Analyze</h2>', unsafe_allow_html=True)
                col1, col2 = st.columns([3, 1])
                with col1:
                    selected_col = st.selectbox("Column:", numeric_cols)
                with col2:
                    st.write(""); st.write("")
                    analyze_btn = st.button("🚀 ANALYZE", use_container_width=True, type="primary")
                
                if analyze_btn:
                    data = df[selected_col].dropna().values
                    if len(data) < 10:
                        st.error(f"⚠️ Need ≥10 data points!")
                    else:
                        with st.spinner("🔄 Analyzing distributions..."):
                            analyzer = DistributionAnalyzer(data)
                            best, score, all_results = analyzer.find_best_distribution()
                            categories = analyzer.get_distribution_categories(all_results)
                            
                            st.session_state.analysis_done = True
                            st.session_state.data = data
                            st.session_state.best = best
                            st.session_state.score = score
                            st.session_state.all_results = all_results
                            st.session_state.categories = categories
                            st.session_state.selected_col = selected_col
                            
                            if ai_explainer.enabled:
                                statistics = {
                                    'mean': np.mean(data),
                                    'std': np.std(data),
                                    'min': np.min(data),
                                    'max': np.max(data),
                                    'n': len(data)
                                }
                                explanation = ai_explainer.generate_explanation(
                                    best['name'], best['category'], best['params'], statistics
                                )
                                st.session_state.explanation = explanation
                
                # Display single column results
                if st.session_state.analysis_done:
                    data = st.session_state.data
                    best = st.session_state.best
                    score = st.session_state.score
                    all_results = st.session_state.all_results
                    categories = st.session_state.categories
                    selected_col = st.session_state.selected_col
                    explanation = st.session_state.explanation
                    
                    # Winner
                    st.markdown(f"""
                    <div class="winner-card">
                        <div class="winner-title">🏆 {best['name']}</div>
                        <p style="font-size:1.3rem;color:#64748b;font-weight:600">
                            Score: {score:.4f} ({score*100:.1f}%) | Category: {best.get('category','Unknown')}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # AI Explanation
                    if ai_explainer.enabled and explanation:
                        st.markdown('<h2 class="section-header">🤖 AI Explanation</h2>', unsafe_allow_html=True)
                        st.markdown(f"""
                        <div class="ai-explanation">
                            <h3 style="color:#667eea;margin-top:0;">💡 What This Means</h3>
                            {explanation}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Viz
                    st.markdown('<h2 class="section-header">📊 Visualization</h2>', unsafe_allow_html=True)
                    fig = create_enhanced_viz(data, best, selected_col)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Stats
                    st.markdown('<h2 class="section-header">📈 Statistics</h2>', unsafe_allow_html=True)
                    c1,c2,c3,c4,c5 = st.columns(5)
                    c1.metric("Mean", f"{np.mean(data):.3f}")
                    c2.metric("Std Dev", f"{np.std(data):.3f}")
                    c3.metric("Min", f"{np.min(data):.3f}")
                    c4.metric("Max", f"{np.max(data):.3f}")
                    c5.metric("Count", f"{len(data)}")
                    
                    # Params
                    if best['params']:
                        st.markdown('<h2 class="section-header">⚙️ Parameters</h2>', unsafe_allow_html=True)
                        params_df = pd.DataFrame([
                            {'Parameter': k, 'Value': f"{v:.4f}" if isinstance(v,(int,float)) else str(v)}
                            for k,v in best['params'].items()
                        ])
                        st.dataframe(params_df, use_container_width=True, hide_index=True)
                    
                    # Top 10
                    st.markdown('<h2 class="section-header">🏆 Top 10</h2>', unsafe_allow_html=True)
                    fig_bar = create_comparison_chart(all_results)
                    st.plotly_chart(fig_bar, use_container_width=True)
                    
                    # Categories
                    st.markdown('<h2 class="section-header">📚 By Category</h2>', unsafe_allow_html=True)
                    for cat, dists in categories.items():
                        with st.expander(f"{cat} ({len(dists)})", expanded=(cat==best.get('category'))):
                            cat_df = pd.DataFrame([
                                {'Rank': i+1, 'Distribution': d['name'], 'Score': f"{d['score']:.4f}"}
                                for i,d in enumerate(dists)
                            ])
                            st.dataframe(cat_df, use_container_width=True, hide_index=True)
                    
                    # Report generation (single column)
                    if REPORT_AVAILABLE:
                        st.markdown('<h2 class="section-header">📄 Generate Report</h2>', unsafe_allow_html=True)
                        st.markdown("""
                        <div class="report-card">
                            <h3 style="color:#667eea;margin-top:0;">📝 Professional Analysis Report</h3>
                            <p style="color:#64748b;">Generate a comprehensive Word document</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        col1, col2, col3 = st.columns([1, 1, 1])
                        with col2:
                            if st.button("📄 Generate Word Report", use_container_width=True, type="primary"):
                                with st.spinner("📝 Generating report..."):
                                    try:
                                        if not ensure_report_folder():
                                            raise Exception("Cannot create report folder")
                                        
                                        report_num = get_next_report_number()
                                        filename = f"report{report_num}.docx"
                                        filepath = REPORT_FOLDER / filename
                                        
                                        statistics = {
                                            'mean': np.mean(data),
                                            'std': np.std(data),
                                            'min': np.min(data),
                                            'max': np.max(data),
                                            'n': len(data)
                                        }
                                        
                                        report_gen = ReportGenerator()
                                        doc = report_gen.generate_report(
                                            data=data,
                                            best_dist=best,
                                            all_results=all_results,
                                            statistics=statistics,
                                            ai_explanation=explanation,
                                            column_name=selected_col
                                        )
                                        
                                        doc.save(str(filepath))
                                        st.success(f"✅ Report saved: `{filepath}`")
                                        
                                        bio = io.BytesIO()
                                        doc.save(bio)
                                        bio.seek(0)
                                        
                                        st.download_button(
                                            label="⬇️ Download Report (.docx)",
                                            data=bio,
                                            file_name=filename,
                                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                            use_container_width=True
                                        )
                                    except Exception as e:
                                        st.error(f"❌ Error: {str(e)}")
            
            # ========== NEW: BATCH MODE ==========
            else:
                st.markdown("""
                <div class="batch-card">
                    <h2 style="color:#e17055;margin-top:0;">🔄 Batch Analysis Mode</h2>
                    <p style="font-size:1.1rem;color:#2d3436;">Analyze multiple columns simultaneously and compare results</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown('<h2 class="section-header">📋 Select Columns</h2>', unsafe_allow_html=True)
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    selected_cols = st.multiselect(
                        "Choose columns to analyze:",
                        numeric_cols,
                        default=st.session_state.batch_selected_cols if st.session_state.batch_selected_cols else []
                    )
                    st.session_state.batch_selected_cols = selected_cols
                
                with col2:
                    st.write("")
                    st.write("")
                    analyze_batch_btn = st.button(
                        f"🚀 ANALYZE {len(selected_cols)} COLUMNS",
                        use_container_width=True,
                        type="primary",
                        disabled=len(selected_cols) < 2
                    )
                
                if len(selected_cols) < 2:
                    st.info("💡 Select at least 2 columns for batch analysis")
                
                if analyze_batch_btn and len(selected_cols) >= 2:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    def progress_callback(current, total, col_name):
                        progress = current / total
                        progress_bar.progress(progress)
                        status_text.text(f"Analyzing {current}/{total}: {col_name}")
                    
                    with st.spinner(f"🔄 Analyzing {len(selected_cols)} columns..."):
                        batch_analyzer = BatchAnalyzer(df)
                        batch_results = batch_analyzer.analyze_columns(
                            selected_cols,
                            progress_callback=progress_callback,
                            verbose=False
                        )
                        
                        st.session_state.batch_analysis_done = True
                        st.session_state.batch_results = batch_results
                        st.session_state.batch_analyzer = batch_analyzer
                        
                        progress_bar.progress(1.0)
                        status_text.text(f"✅ Completed! Analyzed {len(batch_results)} columns")
                
                # Display batch results
                if st.session_state.batch_analysis_done and st.session_state.batch_results:
                    batch_results = st.session_state.batch_results
                    batch_analyzer = st.session_state.batch_analyzer
                    
                    st.markdown('<h2 class="section-header">📊 Batch Analysis Results</h2>', unsafe_allow_html=True)
                    
                    # Summary metrics
                    col1, col2, col3, col4 = st.columns(4)
                    comparison = batch_analyzer.get_comparison_metrics()
                    
                    col1.metric("Columns Analyzed", comparison['total_columns'])
                    col2.metric("Unique Distributions", comparison['unique_distributions'])
                    col3.metric("Avg Fit Score", f"{comparison['average_fit_score']:.3f}")
                    col4.metric("Best Column", comparison['best_fitting_column'][:15] + "...")
                    
                    # Summary table
                    st.markdown("### 📋 Summary Table")
                    summary_df = batch_analyzer.get_summary_dataframe()
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)
                    
                    # Visualizations
                    visualizer = ComparisonVisualizer(batch_results)
                    
                    tab1, tab2, tab3, tab4, tab5 = st.tabs([
                        "📊 Score Comparison", "🔥 Heatmap", "📈 Distribution Frequency",
                        "🎯 Side-by-Side", "📉 Statistics"
                    ])
                    
                    with tab1:
                        fig = visualizer.create_score_comparison_chart()
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with tab2:
                        fig = visualizer.create_comparison_heatmap()
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with tab3:
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            fig = visualizer.create_distribution_family_chart()
                            st.plotly_chart(fig, use_container_width=True)
                        with col2:
                            fig = visualizer.create_category_pie_chart()
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with tab4:
                        max_cols = st.slider("Columns to display:", 2, min(8, len(batch_results)), 4)
                        fig = visualizer.create_side_by_side_distributions(max_columns=max_cols)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with tab5:
                        fig = visualizer.create_statistics_comparison()
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Export options
                    st.markdown('<h2 class="section-header">💾 Export Results</h2>', unsafe_allow_html=True)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 📗 Excel Export")
                        if st.button("📗 Generate Excel Report", use_container_width=True):
                            with st.spinner("📗 Creating Excel report..."):
                                try:
                                    excel_filename = f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                                    excel_path = REPORT_FOLDER / excel_filename
                                    
                                    exporter = ExcelExporter(batch_results)
                                    exporter.export_full_report(str(excel_path))
                                    
                                    with open(excel_path, 'rb') as f:
                                        st.download_button(
                                            label="⬇️ Download Excel Report",
                                            data=f,
                                            file_name=excel_filename,
                                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                            use_container_width=True
                                        )
                                    st.success(f"✅ Excel saved: `{excel_path}`")
                                except Exception as e:
                                    st.error(f"❌ Excel error: {e}")
                    
                    with col2:
                        if REPORT_AVAILABLE:
                            st.markdown("#### 📄 Word Export")
                            if st.button("📄 Generate Word Report", use_container_width=True):
                                with st.spinner("📄 Creating Word report..."):
                                    try:
                                        word_filename = f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
                                        word_path = REPORT_FOLDER / word_filename
                                        
                                        report_gen = ReportGenerator()
                                        doc = report_gen.generate_batch_report(batch_results, batch_analyzer)
                                        doc.save(str(word_path))
                                        
                                        bio = io.BytesIO()
                                        doc.save(bio)
                                        bio.seek(0)
                                        
                                        st.download_button(
                                            label="⬇️ Download Word Report",
                                            data=bio,
                                            file_name=word_filename,
                                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                            use_container_width=True
                                        )
                                        st.success(f"✅ Word saved: `{word_path}`")
                                    except Exception as e:
                                        st.error(f"❌ Word error: {e}")
    
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

st.markdown("---")
st.markdown("""
<div style='text-align:center;padding:2rem;'>
    <h3 style='color:#667eea;'>Vasuki Distribution Analyzer</h3>
    <p style='color:#64748b;'>📊 15 Distributions | 🔄 Batch Mode | Professional Reports | Made by Mr. Chetan Savani</p>
</div>
""", unsafe_allow_html=True)