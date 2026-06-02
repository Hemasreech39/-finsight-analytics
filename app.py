import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LinearRegression
import io

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Finance Analyzer",
    page_icon="💰",
    layout="wide"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background-color: #F0F2F6; }

    /* Top nav bar feel */
    .brand-header {
        background: linear-gradient(135deg, #1B4F72, #2E86AB);
        padding: 18px 32px;
        border-radius: 14px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .brand-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: white;
        margin: 0;
        letter-spacing: -0.3px;
    }
    .brand-sub {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.75);
        margin: 2px 0 0 0;
    }
    .brand-badge {
        background: rgba(255,255,255,0.15);
        color: white;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        border: 1px solid rgba(255,255,255,0.25);
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        border-top: 3px solid #2E86AB;
    }
    [data-testid="metric-container"] label {
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.8px !important;
        color: #6B7280 !important;
    }
    [data-testid="metric-container"] [data-testid="metric-value"] {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: #111827 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: white;
        border-radius: 10px;
        padding: 4px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        gap: 2px;
        margin-bottom: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 22px;
        font-weight: 500;
        font-size: 0.88rem;
        color: #6B7280;
    }
    .stTabs [aria-selected="true"] {
        background: #1B4F72 !important;
        color: white !important;
    }

    /* Section title */
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #111827;
        margin-bottom: 4px;
        padding-bottom: 8px;
        border-bottom: 2px solid #E5E7EB;
    }
    .section-caption {
        font-size: 0.8rem;
        color: #9CA3AF;
        margin-bottom: 16px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: white;
        border-right: 1px solid #E5E7EB;
    }
    [data-testid="stSidebar"] h2 {
        font-size: 1rem;
        font-weight: 600;
        color: #374151;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background: white;
        border: 1px solid #E5E7EB !important;
        border-radius: 10px !important;
        margin-bottom: 8px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 0.78rem;
        padding: 20px 0 8px 0;
        border-top: 1px solid #E5E7EB;
        margin-top: 32px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Models ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open('finance_classifier.pkl', 'rb') as f:
        clf = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return clf, tfidf

clf, tfidf = load_models()

# ─── Category Colors ─────────────────────────────────────────────────────────
CAT_COLORS = {
    'Food & Dining': '#E91E63',
    'Groceries': '#9C27B0',
    'Transport': '#3F51B5',
    'Shopping': '#2196F3',
    'Entertainment': '#00BCD4',
    'Health': '#4CAF50',
    'Utilities': '#FF9800',
    'Rent': '#FF5722',
    'Education': '#795548',
    'Subscriptions': '#607D8B'
}

# ─── Peer Benchmarks (avg monthly spending for young professionals) ───────────
BENCHMARKS = {
    'Food & Dining': 450,
    'Groceries': 400,
    'Transport': 300,
    'Shopping': 300,
    'Entertainment': 80,
    'Health': 100,
    'Utilities': 200,
    'Rent': 1200,
    'Education': 80,
    'Subscriptions': 60
}

# ─── Helper Functions ─────────────────────────────────────────────────────────
def categorize_transactions(df):
    merchants = df['Merchant'].astype(str)
    X = tfidf.transform(merchants)
    df['Predicted_Category'] = clf.predict(X)
    return df

def detect_spikes(df):
    spikes = []
    for cat in df['Category'].unique() if 'Category' in df.columns else df['Predicted_Category'].unique():
        col = 'Category' if 'Category' in df.columns else 'Predicted_Category'
        cat_data = df[df[col] == cat]['Amount']
        mean = cat_data.mean()
        std = cat_data.std()
        if std > 0:
            spike_txns = df[(df[col] == cat) & (df['Amount'] > mean + 2*std)]
            for _, row in spike_txns.iterrows():
                spikes.append({
                    'Date': row['Date'],
                    'Merchant': row['Merchant'],
                    'Amount': row['Amount'],
                    'Category': cat,
                    'Normal Avg': f"${mean:.2f}"
                })
    return pd.DataFrame(spikes)

def predict_next_month(df, cat_col):
    df['MonthNum'] = pd.to_datetime(df['Date']).dt.month
    monthly_cat = df.groupby(['MonthNum', cat_col])['Amount'].sum().reset_index()
    predictions = {}
    for cat in df[cat_col].unique():
        cat_data = monthly_cat[monthly_cat[cat_col] == cat]
        if len(cat_data) >= 2:
            X_m = cat_data['MonthNum'].values.reshape(-1, 1)
            y_m = cat_data['Amount'].values
            model = LinearRegression()
            model.fit(X_m, y_m)
            pred = model.predict([[df['MonthNum'].max() + 1]])[0]
            predictions[cat] = round(max(pred, 0), 2)
    return predictions

def savings_coach(monthly_avg, benchmarks):
    tips = []
    for cat, avg in monthly_avg.items():
        if cat in benchmarks:
            diff = avg - benchmarks[cat]
            if diff > 50:
                pct = (diff / benchmarks[cat]) * 100
                tips.append({
                    'Category': cat,
                    'Your Monthly Avg': f"${avg:.2f}",
                    'Peer Benchmark': f"${benchmarks[cat]:.2f}",
                    'Overspending By': f"${diff:.2f} ({pct:.0f}% above avg)",
                    'Tip': get_saving_tip(cat)
                })
    return pd.DataFrame(tips)

def get_saving_tip(cat):
    tips = {
        'Food & Dining': 'Cook 3 more meals at home per week — saves ~$150/month',
        'Shopping': 'Try a 48-hour rule before purchases — reduces impulse buys by 30%',
        'Transport': 'Combine errands or use public transit 2x/week to cut fuel costs',
        'Subscriptions': 'Audit subscriptions — cancel unused ones (avg person has 4 forgotten subs)',
        'Entertainment': 'Use free streaming tiers or share accounts to halve costs',
        'Groceries': 'Plan weekly meals and buy store brands — saves 20-30%',
        'Health': 'Use GoodRx for prescriptions and preventive care to reduce costs',
        'Utilities': 'Unplug idle electronics and adjust thermostat by 2° to save 10%',
        'Education': 'Check if employer/university offers free access to learning platforms',
        'Rent': 'Consider a roommate or negotiate lease renewal for better rates'
    }
    return tips.get(cat, 'Review and reduce where possible')

# ─── UI ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="brand-header">
    <div>
        <p class="brand-title">FinSight Analytics</p>
        <p class="brand-sub">Personal Finance Intelligence Platform</p>
    </div>
    <span class="brand-badge">ML-Powered</span>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("Upload Statement")
    uploaded_file = st.file_uploader(
        "Upload CSV (Date, Merchant, Amount)",
        type=['csv'],
        help="CSV must have columns: Date, Merchant, Amount"
    )
    st.markdown("---")
    st.markdown("**No CSV file?**")
    if st.button("Load Sample Data", use_container_width=True):
        st.session_state['use_sample'] = True

    st.markdown("---")
    st.markdown("**Required CSV Format:**")
    st.code("Date,Merchant,Amount\n2024-01-01,Starbucks,5.75\n2024-01-02,Amazon,45.99")

# Load data
df = None

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df['Date'] = pd.to_datetime(df['Date'])
    if 'Category' not in df.columns:
        df = categorize_transactions(df)
        cat_col = 'Predicted_Category'
    else:
        cat_col = 'Category'
    st.sidebar.success(f"✅ Loaded {len(df)} transactions")

elif st.session_state.get('use_sample'):
    df = pd.read_csv('transactions.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    cat_col = 'Category'
    st.sidebar.success(f"✅ Sample data loaded ({len(df)} transactions)")

if df is not None:
    df['MonthNum'] = df['Date'].dt.month
    df['Month'] = df['Date'].dt.strftime('%b')

    # ── KPI Metrics ──────────────────────────────────────────────────────────
    total_spend = df['Amount'].sum()
    monthly_avg = df.groupby('MonthNum')['Amount'].sum().mean()
    top_category = df.groupby(cat_col)['Amount'].sum().idxmax()
    top_merchant = df.groupby('Merchant')['Amount'].sum().idxmax()

    k1, k2, k3, k4 = st.columns(4)
    def kpi_card(col, label, value):
        col.markdown(f"""
        <div style="background:white;border-radius:12px;padding:20px 24px;
                    box-shadow:0 1px 4px rgba(0,0,0,0.08);border-top:3px solid #2E86AB;
                    min-height:90px;">
            <p style="font-size:0.72rem;font-weight:600;text-transform:uppercase;
                      letter-spacing:0.8px;color:#6B7280;margin:0 0 6px 0;">{label}</p>
            <p style="font-size:1.5rem;font-weight:700;color:#111827;margin:0;
                      white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{value}</p>
        </div>
        """, unsafe_allow_html=True)

    kpi_card(k1, "Total Spent", f"${total_spend:,.2f}")
    kpi_card(k2, "Monthly Average", f"${monthly_avg:,.2f}")
    kpi_card(k3, "Top Category", top_category)
    kpi_card(k4, "Top Merchant", top_merchant)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "Spending Overview",
        "Next Month Forecast",
        "Anomaly Detection",
        "Savings Coach"
    ])

    with tab1:
        st.subheader("Spending Breakdown")
        col1, col2 = st.columns(2)

        with col1:
            # Pie chart — legend instead of labels to avoid overlap
            cat_totals = df.groupby(cat_col)['Amount'].sum().sort_values(ascending=False)
            colors = [CAT_COLORS.get(c, '#999') for c in cat_totals.index]
            fig, ax = plt.subplots(figsize=(8, 6))
            wedges, texts, autotexts = ax.pie(
                cat_totals, autopct='%1.1f%%',
                colors=colors, startangle=90,
                pctdistance=0.75, wedgeprops=dict(width=0.6)  # donut style
            )
            for at in autotexts:
                at.set_fontsize(8)
                at.set_color('white')
                at.set_fontweight('bold')
            ax.legend(wedges, cat_totals.index,
                      loc='center left', bbox_to_anchor=(0.85, 0.5),
                      fontsize=9, frameon=False)
            ax.set_title('Spending by Category', fontweight='bold', fontsize=13, pad=20)
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            st.pyplot(fig)
            plt.close()

        with col2:
            # Monthly trend
            monthly = df.groupby('MonthNum')['Amount'].sum()
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(monthly.index, monthly.values, marker='o',
                    color='#E91E63', linewidth=2.5, markersize=8)
            ax.fill_between(monthly.index, monthly.values, alpha=0.12, color='#E91E63')
            for x, y in zip(monthly.index, monthly.values):
                ax.annotate(f'${y:,.0f}', (x, y), textcoords='offset points',
                            xytext=(0, 10), ha='center', fontsize=7.5, color='#444')
            ax.set_xticks(range(1, 13))
            ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                                 'Jul','Aug','Sep','Oct','Nov','Dec'], fontsize=9)
            ax.set_title('Monthly Spending Trend', fontweight='bold', fontsize=13)
            ax.set_ylabel('Total Spending ($)', fontsize=10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_facecolor('white')
            fig.patch.set_facecolor('white')
            st.pyplot(fig)
            plt.close()

        # Category table
        st.subheader("Category Summary")
        summary = df.groupby(cat_col)['Amount'].agg(['sum','mean','count']).round(2)
        summary.columns = ['Total Spent', 'Avg Transaction', 'Transactions']
        summary = summary.sort_values('Total Spent', ascending=False)
        summary['Total Spent'] = summary['Total Spent'].map('${:,.2f}'.format)
        summary['Avg Transaction'] = summary['Avg Transaction'].map('${:,.2f}'.format)
        st.dataframe(summary, use_container_width=True, hide_index=False)

    with tab2:
        st.markdown('<p class="section-title">Next Month Forecast</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-caption">Predicted spending by category using Linear Regression, compared to peer benchmarks</p>', unsafe_allow_html=True)

        predictions = predict_next_month(df, cat_col)
        total_pred = sum(predictions.values())
        delta_avg = total_pred - monthly_avg
        delta_color = "#16A34A" if delta_avg < 0 else "#DC2626"
        delta_sign = "+" if delta_avg > 0 else ""

        st.markdown(f"""
        <div style="background:white;border-radius:12px;padding:20px 28px;
                    box-shadow:0 1px 4px rgba(0,0,0,0.08);border-left:4px solid #2E86AB;
                    margin-bottom:20px;display:inline-block;min-width:280px;">
            <p style="font-size:0.72rem;font-weight:600;text-transform:uppercase;
                      letter-spacing:0.8px;color:#6B7280;margin:0 0 4px 0;">Total Predicted — Next Month</p>
            <p style="font-size:2rem;font-weight:700;color:#111827;margin:0;">${total_pred:,.2f}</p>
            <p style="font-size:0.82rem;color:{delta_color};margin:4px 0 0 0;font-weight:500;">
                {delta_sign}${delta_avg:,.2f} vs your monthly average
            </p>
        </div>
        """, unsafe_allow_html=True)

        cols = st.columns(5)
        for i, (cat, pred) in enumerate(sorted(predictions.items(), key=lambda x: x[1], reverse=True)):
            benchmark = BENCHMARKS.get(cat, pred)
            delta = pred - benchmark
            color = "#DC2626" if delta > 0 else "#16A34A"
            sign = "+" if delta > 0 else ""
            cols[i % 5].markdown(f"""
            <div style="background:white;border-radius:10px;padding:14px 16px;
                        box-shadow:0 1px 4px rgba(0,0,0,0.07);margin-bottom:10px;
                        border-top:2px solid #E5E7EB;">
                <p style="font-size:0.72rem;color:#6B7280;font-weight:600;
                          text-transform:uppercase;letter-spacing:0.5px;margin:0 0 4px 0;">{cat}</p>
                <p style="font-size:1.1rem;font-weight:700;color:#111827;margin:0;">${pred:,.0f}</p>
                <p style="font-size:0.75rem;color:{color};margin:2px 0 0 0;font-weight:500;">
                    {sign}${delta:,.0f} vs peers
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Prediction chart
        fig, ax = plt.subplots(figsize=(12, 5))
        cats = list(predictions.keys())
        vals = list(predictions.values())
        bench_vals = [BENCHMARKS.get(c, v) for c, v in zip(cats, vals)]
        x = np.arange(len(cats))
        bars1 = ax.bar(x - 0.2, vals, 0.4, label='Your Prediction', color='#E91E63', alpha=0.85)
        bars2 = ax.bar(x + 0.2, bench_vals, 0.4, label='Peer Benchmark', color='#3F51B5', alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30, ha='right')
        ax.set_title('Your Predicted Spending vs Peer Benchmarks', fontweight='bold')
        ax.set_ylabel('Amount ($)')
        ax.legend()
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.markdown('<p class="section-title">Anomaly Detection</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-caption">Transactions more than 2 standard deviations above your category average</p>', unsafe_allow_html=True)
        spikes = detect_spikes(df)
        if not spikes.empty:
            spikes['Date'] = pd.to_datetime(spikes['Date']).dt.strftime('%Y-%m-%d')
            spikes['Amount'] = spikes['Amount'].map('${:,.2f}'.format)
            st.dataframe(spikes, use_container_width=True, hide_index=True)
            st.warning(f"Found {len(spikes)} unusual transactions. Review these carefully.")
        else:
            st.success("No unusual spending detected. Your transactions look consistent.")

    with tab4:
        st.markdown('<p class="section-title">Savings Coach</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-caption">Personalized recommendations based on your spending vs peer benchmarks</p>', unsafe_allow_html=True)

        monthly_avg_cat = df.groupby(cat_col)['Amount'].sum() / df['MonthNum'].nunique()
        tips_df = savings_coach(monthly_avg_cat.to_dict(), BENCHMARKS)

        if not tips_df.empty:
            for _, row in tips_df.iterrows():
                with st.expander(f"{row['Category']}  —  Overspending by {row['Overspending By']}"):
                    col1, col2 = st.columns(2)
                    col1.metric("Your Monthly Avg", row['Your Monthly Avg'])
                    col2.metric("Peer Benchmark", row['Peer Benchmark'])
                    st.info(row['Tip'])
        else:
            st.success("Your spending is within peer benchmarks across all categories.")

        if not tips_df.empty:
            potential = sum([
                float(monthly_avg_cat.get(row['Category'], 0)) - BENCHMARKS.get(row['Category'], 0)
                for _, row in tips_df.iterrows()
                if monthly_avg_cat.get(row['Category'], 0) > BENCHMARKS.get(row['Category'], 0)
            ])
            st.metric("Potential Monthly Savings", f"${potential:,.2f}",
                      delta=f"${potential*12:,.2f}/year if maintained")

else:
    # Landing page
    st.markdown("""
    <div style="max-width: 700px; margin: 40px auto 0 auto;">
        <h2 style="font-size:1.7rem; font-weight:700; color:#111827; margin-bottom:8px;">
            Take control of your finances
        </h2>
        <p style="color:#6B7280; font-size:1rem; margin-bottom:32px;">
            Upload your bank statement CSV to get an instant breakdown of your spending,
            ML-powered predictions, and personalized savings recommendations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style="background:white;border-radius:12px;padding:24px;box-shadow:0 1px 4px rgba(0,0,0,0.08);border-top:3px solid #2E86AB;">
            <p style="font-weight:600;color:#111827;margin-bottom:6px;">Spending Overview</p>
            <p style="color:#6B7280;font-size:0.88rem;margin:0;">Category breakdown, monthly trends, and top merchants — all in one view.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:white;border-radius:12px;padding:24px;box-shadow:0 1px 4px rgba(0,0,0,0.08);border-top:3px solid #2E86AB;">
            <p style="font-weight:600;color:#111827;margin-bottom:6px;">Next Month Forecast</p>
            <p style="color:#6B7280;font-size:0.88rem;margin:0;">Linear regression model predicts your spending by category and compares to peer benchmarks.</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background:white;border-radius:12px;padding:24px;box-shadow:0 1px 4px rgba(0,0,0,0.08);border-top:3px solid #2E86AB;">
            <p style="font-weight:600;color:#111827;margin-bottom:6px;">Savings Coach</p>
            <p style="color:#6B7280;font-size:0.88rem;margin:0;">Identifies where you overspend vs peers and gives actionable tips to save more each month.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <p style="color:#9CA3AF;font-size:0.82rem;text-align:center;">
        Your data stays on your device — nothing is stored or transmitted.
    </p>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    FinSight Analytics &nbsp;|&nbsp; Built by Hemasree Chilamkurthy &nbsp;|&nbsp;
    MS Computer Science, UAB &nbsp;|&nbsp; github.com/Hemasreech39
</div>
""", unsafe_allow_html=True)
