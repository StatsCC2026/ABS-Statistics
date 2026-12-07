"""Statistics for Managers — run with: python -m streamlit run App1.py
Install: python -m pip install streamlit pandas numpy openpyxl matplotlib
"""
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(
        "Launch this app with: "
        "python -m streamlit run App1.py"
    )

st.set_page_config(page_title='Statistics for Managers', layout='centered')
st.markdown('''<style>
.block-container {max-width: 760px; padding-top: 2rem; padding-bottom: 7rem;}
div[data-testid="stRadio"]:has(input[name]) { }
div[data-testid="stRadio"] {position: fixed; bottom: 0; left: 0; right: 0; z-index: 999; background: var(--background-color, white); padding: 12px 16px max(18px, env(safe-area-inset-bottom)); border-top: 1px solid #aaa;}
div[data-testid="stRadio"] [role="radiogroup"] {justify-content: space-around; max-width: 760px; margin: auto; flex-wrap: nowrap;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def sheets(raw):
    with pd.ExcelFile(io.BytesIO(raw), engine='openpyxl') as book:
        return book.sheet_names

@st.cache_data
def read_sheet(raw, sheet):
    return pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine='openpyxl')

def frequency(x, bins):
    counts, edges = np.histogram(x, bins=bins)
    pct = counts / len(x) * 100
    labels = [f'[{a:.6g}, {b:.6g}{"]" if i == len(counts)-1 else ")"}'
              for i, (a,b) in enumerate(zip(edges[:-1], edges[1:]))]
    table = pd.DataFrame({'Class interval': labels, 'Frequency': counts,
                          'Percent': pct, 'Cumulative %': np.cumsum(pct)})
    return table, edges

st.title('Statistics for Managers')
st.subheader('Descriptive Statistics')
upload = st.file_uploader('1. Select an Excel file', type=['xlsx', 'xlsm'])
if upload is None:
    st.info('Choose an Excel workbook to begin. The first row should contain column headings.')
    st.stop()
try:
    raw = upload.getvalue()
    sheet = st.selectbox('2. Select worksheet', sheets(raw))
    df = read_sheet(raw, sheet)
except Exception as exc:
    st.error(f'Unable to read workbook: {exc}')
    st.stop()
columns = df.select_dtypes(include='number').columns.tolist()
if not columns:
    st.warning('No numeric columns found. Check that Excel values are stored as numbers.')
    st.stop()
variable = st.selectbox('3. Select numerical variable', columns)
x = pd.to_numeric(df[variable], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
if x.empty:
    st.warning('No valid numerical observations in this column.')
    st.stop()
key = (raw, sheet, variable)
if st.button('Analyse Data', type='primary', use_container_width=True):
    st.session_state['analysed'] = key
if st.session_state.get('analysed') != key:
    st.info('Select Analyse Data to generate results.')
    st.stop()
n = len(x)
st.caption(f'{variable} | Valid observations: {n:,} | Excluded: {len(df)-n:,}')
view = st.radio('Output options', ['Metrics', 'Tables', 'Visuals'], horizontal=True, label_visibility='collapsed')

def fmt(v):
    return f'{v:,.4f}' if pd.notna(v) and np.isfinite(v) else 'N/A'

if view == 'Metrics':
    st.subheader('Descriptive measures')
    a,b = st.columns(2)
    a.metric('Mean', fmt(x.mean()))
    b.metric('Median', fmt(x.median()))
    a.metric('Standard deviation', fmt(x.std(ddof=1)))
    b.metric('Skewness coefficient', fmt(x.skew() if n >= 3 and x.nunique() > 1 else np.nan))
    st.caption('Sample standard deviation (n − 1 denominator). Adjusted Fisher–Pearson sample skewness. Skewness requires at least three observations and nonzero variation.')
else:
    default_bins = 1 if x.nunique() == 1 else min(30, max(2, int(np.ceil(np.log2(n)+1))))
    bins = st.number_input('Number of class intervals', min_value=1, max_value=50, value=default_bins, step=1, key=f'bins_{sheet}_{variable}')
    table, edges = frequency(x, int(bins))
    if view == 'Tables':
        st.subheader('Grouped frequency distribution')
        total = pd.DataFrame([{'Class interval':'Total','Frequency':n,'Percent':100.,'Cumulative %':100.}])
        output = pd.concat([table,total], ignore_index=True)
        st.dataframe(output, hide_index=True, use_container_width=True, column_config={'Percent':st.column_config.NumberColumn(format='%.2f'), 'Cumulative %':st.column_config.NumberColumn(format='%.2f')})
        st.caption('Intervals include the lower bound and exclude the upper bound, except the final interval, which includes both.')
        st.download_button('Download frequency table (CSV)', output.to_csv(index=False).encode('utf-8'), 'frequency.csv', 'text/csv')
    else:
        st.subheader('Histogram')
        fig, ax = plt.subplots(figsize=(6,4), layout='constrained')
        ax.hist(x, bins=edges, color='#5186ba', edgecolor='white')
        ax.set(xlabel=str(variable), ylabel='Frequency')
        st.pyplot(fig); plt.close(fig)
        st.subheader('Box plot')
        fig, ax = plt.subplots(figsize=(6,2.5), layout='constrained')
        ax.boxplot(x, vert=False, patch_artist=True, boxprops={'facecolor':'#b9d6ec'}, medianprops={'color':'#173b60'})
        ax.set_xlabel(str(variable)); ax.set_yticks([])
        st.pyplot(fig); plt.close(fig)
        st.caption('Whiskers extend to the most extreme observations within 1.5 × IQR; points beyond are potential outliers.')
