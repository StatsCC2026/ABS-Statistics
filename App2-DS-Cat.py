"""Statistics for Managers — run with: python -m streamlit run App2-DS-Cat.py
Install: python -m pip install streamlit pandas numpy openpyxl matplotlib
"""
import io
import hashlib
import textwrap
from decimal import Decimal, InvalidOperation
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(
        "Launch this app with: "
        "python -m streamlit run App2-DS-Cat1.py"
    )

st.set_page_config(page_title= 'X-Static: Statistics for Managers', layout='centered')
st.markdown('''<style>
.block-container {max-width: 760px; padding-top: 2rem; padding-bottom: 7rem;}
div[data-testid="stRadio"]:has(input[name]) { }
div[data-testid="stRadio"] {position: fixed; bottom: 0; left: 0; right: 0; z-index: 999; background: var(--background-color, white); padding: 12px 16px max(18px, env(safe-area-inset-bottom)); border-top: 1px solid #aaa;}
div[data-testid="stRadio"] [role="radiogroup"] {justify-content: space-around; gap: 4px; max-width: 760px; margin: auto; flex-wrap: nowrap;}
@media (max-width: 480px) {
 div[data-testid="stRadio"] {padding-left: 4px; padding-right: 4px;}
 div[data-testid="stRadio"] [role="radiogroup"] label {margin: 0; gap: 3px;}
 div[data-testid="stRadio"] [role="radiogroup"] label p {font-size: 12px;}
}
</style>''', unsafe_allow_html=True)

@st.cache_data
def sheets(raw):
    with pd.ExcelFile(io.BytesIO(raw), engine='openpyxl') as book:
        return book.sheet_names

@st.cache_data
def read_sheet(raw, sheet):
    return pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine='openpyxl', keep_default_na=False)

def frequency(x):
    counts = x.value_counts(sort=False)
    # Sort numeric category codes numerically; otherwise sort alphabetically.
    def category_key(label):
        text = str(label)
        try:
            number = Decimal(text.strip())
            if number.is_finite():
                return (0, number, text.casefold(), text)
        except InvalidOperation:
            pass
        return (1, text.casefold(), text)
    counts = counts.reindex(sorted(counts.index, key=category_key))
    return pd.DataFrame({'Category': counts.index, 'Count': counts.values,
                         'Percentage': counts.values / len(x) * 100})


def confidence_intervals(table, n):
    # Individual 95% Wilson score intervals for population proportions.
    z = 1.959963984540054
    p = table['Count'].to_numpy(dtype=float) / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denominator
    half = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denominator
    return pd.DataFrame({'Category': table['Category'].to_numpy(),
                         'Lower 95% limit': 100*np.clip(centre-half, 0, 1),
                         'Upper 95% limit': 100*np.clip(centre+half, 0, 1)})


def confidence_chart(ci):
    labels = [textwrap.fill(str(v), 20) for v in ci['Category']]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, max(2.6, 1.5 + .65*sum(max(1, len(v.splitlines())) for v in labels))), layout='constrained')
    dark = '#173b60'
    for i, (lo, hi) in enumerate(zip(ci['Lower 95% limit'], ci['Upper 95% limit'])):
        ax.hlines(i, 0, 100, color='#a0a0a0', linewidth=1)
        ax.hlines(i, lo, hi, color=dark, linewidth=4)
        # Draw inward-facing square brackets at the confidence limits.
        arm = min(1.5, (hi-lo)/3)
        ax.plot([lo+arm, lo, lo, lo+arm], [i-.13, i-.13, i+.13, i+.13], color=dark, linewidth=2, solid_capstyle='butt')
        ax.plot([hi-arm, hi, hi, hi-arm], [i-.13, i-.13, i+.13, i+.13], color=dark, linewidth=2, solid_capstyle='butt')
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_xlim(-2, 102)
    ax.set_xticks(np.arange(0, 101, 20), [f'{v}%' for v in range(0,101,20)])
    ax.set_xlabel('Population proportion (%)')
    ax.tick_params(axis='y', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def charts(table, variable):
    labels = table['Category'].astype(str).tolist()
    counts = table['Count'].tolist()
    pct = table['Percentage'].tolist()
    n = sum(counts)
    modal = table['Count'].eq(max(counts)).tolist() if len(set(counts)) > 1 or len(counts) == 1 else [False]*len(counts)
    colors = ['#e5a33c' if m else '#5186ba' for m in modal]
    legend = [f'{label} — {count:,} ({share:.1f}%)' for label,count,share in zip(labels,counts,pct)]
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(6, max(3.5, .85*len(labels)+3)), layout='constrained')
    y = np.arange(len(labels))
    bars = ax.barh(y, pct, color=colors, edgecolor='white')
    ax.set_yticks(y, [textwrap.fill(s, 24) for s in labels])
    ax.invert_yaxis()
    ax.set(xlabel='Percentage of sample (%)', xlim=(0, 120))
    ax.set_xticks(np.arange(0,101,20))
    ax.bar_label(bars, labels=[f'{v:.1f}% ({c:,})' for v,c in zip(pct,counts)], padding=3, fontsize=9)
    ax.legend(handles=[Patch(color=c, label=textwrap.fill(s, 55)) for c,s in zip(colors,legend)], title=f'Total sample: n = {n:,}', loc='upper center', bbox_to_anchor=(.5,-.13), frameon=False, fontsize=9)
    fig2, ax2 = plt.subplots(figsize=(6, max(5, 4+.28*len(labels))), layout='constrained')
    palette = plt.get_cmap('tab20')
    wedges, _, _ = ax2.pie(counts, colors=[palette(i%20) for i in range(len(labels))], startangle=90, counterclock=False, autopct=lambda v: f'{v:.1f}%' if v>=4 else '', wedgeprops={'edgecolor':'white'}, textprops={'fontsize':9})
    ax2.legend(wedges, [textwrap.fill(s, 55) for s in legend], title=f'Total sample: n = {n:,}', loc='upper center', bbox_to_anchor=(.5,-.03), frameon=False, fontsize=9)
    return fig, fig2

st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
# st.title('X-Static: Statistics for Managers')
st.markdown('<h3 style="font-size: 20pt; color: maroon;">Descriptive Statistics:<br>Categorical Data</h3>', unsafe_allow_html=True)
# st.subheader('Descriptive Statistics: Categorical Data')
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
if not len(df.columns):
    st.warning('No columns found.'); st.stop()
variable = st.selectbox('3. Select categorical variable', df.columns.tolist())
st.caption('Select a text category or a numerically coded categorical variable.')
x = df[variable].dropna().astype(str)
x = x[x.str.strip().ne('')]
if x.empty:
    st.warning('No valid categorical observations in this column.'); st.stop()
scenario = st.text_area('Scenario', max_chars=300, height=100,
                        placeholder='e.g. Customer satisfaction ratings collected to improve service quality.',
                        help='Optional: describe the business context or purpose (maximum 300 characters).',
                        key='scenario_input').strip()
key = (hashlib.sha256(raw).hexdigest(), sheet, variable, scenario)
if st.button('Analyse Data', type='primary', use_container_width=True):
    st.session_state['analysed'] = key
if st.session_state.get('analysed') != key:
    st.info('Select Analyse Data to generate results.'); st.stop()
n = len(x)
table = frequency(x)
ci = confidence_intervals(table, n)
maximum = int(table['Count'].max())
mask = table['Count'].eq(maximum)
if len(table)>1 and mask.all():
    mask[:] = False
modes = table.loc[mask, 'Category'].tolist()
st.caption(f'{variable} | Valid observations: {n:,} | Excluded: {len(df)-n:,}')
view = st.radio('Output options', ['Metrics', 'Tables', 'Visuals', 'Interpretation'], horizontal=True, label_visibility='collapsed')
if view == 'Interpretation':
    import re
    st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
    # st.subheader('Management interpretation')

    def words(value):
        return re.sub(r'[^a-z0-9]+', ' ', re.sub(r'([a-z])([A-Z])', r'\1 \2', str(value)).lower())

    contexts = [
        (r'\b(satisfaction|rating|ratings|feedback|complaints|service quality)\b', 'customer experience', 'prioritise service improvements by examining unfavourable responses and their causes'),
        (r'\b(defect|defects|quality|fault|faults|reject|rejected|failure|failures)\b', 'quality control', 'investigate undesirable outcomes and prioritise corrective action according to frequency and severity'),
        (r'\b(payment|payments|cash|card|credit|debit)\b', 'payment preferences', 'align payment facilities with customer usage while retaining suitable alternatives'),
        (r'\b(product|products|brand|brands|purchase|purchases|preference|preferences|sales)\b', 'product or purchasing preferences', 'align stock, marketing and product offerings with observed demand while considering profitability'),
        (r'\b(employee|employees|staff|department|departments|occupation|job)\b', 'workforce composition', 'review staffing and resource allocation across relevant groups'),
        (r'\b(region|regions|location|locations|branch|branches|province|country)\b', 'geographical or branch composition', 'review resource allocation across locations, taking account of their different sizes and needs'),
        (r'\b(age|gender|demographic|demographics|education)\b', 'demographic composition', 'assess whether the groups are adequately represented and whether their needs differ'),
        (r'\b(channel|channels|online|retail|delivery|transport)\b', 'channel or delivery preferences', 'review capacity and accessibility across the observed channels'),
    ]

    def find_context(value):
        return next(((label, action) for pattern, label, action in contexts
                     if re.search(pattern, words(value))), None)

    scenario_match = find_context(scenario) if scenario else None
    match = scenario_match or find_context(variable) or find_context(sheet)
    st.text(f'Variable: {variable} | Worksheet: {sheet}')
    if scenario:
        st.markdown('**Scenario supplied by the user**')
        st.write(scenario)
    if match:
        st.write(f'The available context suggests a focus on {match[0]}. Confirm the category definitions before applying the findings.')
    else:
        st.write('Use the supplied scenario and category definitions to establish the business meaning of these results.' if scenario else 'Confirm what the categories represent and the purpose of the analysis before applying the findings.')

    k = len(table)
    ranked = table.sort_values('Count', ascending=False, kind='stable')
    top = ranked.iloc[0]
    bottom = ranked.iloc[-1]
    st.markdown('**1. Most frequently occurring category (mode)**')
    if k == 1:
        st.write(f'All {n:,} valid observations belong to {top.Category} (100%). No other category is observed in this sample.')
    elif not modes:
        st.write(f'All {k:,} categories occur equally often ({maximum/n:.1%} each). No category is more common than another.')
    elif len(modes) == 1:
        st.write(f'{modes[0]} is the most common category, accounting for {maximum:,} observations ({maximum/n:.1%}). ' + ('It represents a majority of the sample.' if maximum/n > .5 else 'It is the largest group but does not represent a majority of the sample.'))
    else:
        st.write(f'{", ".join(map(str, modes))} share the highest frequency, with {maximum:,} observations ({maximum/n:.1%}) each.')
    if scenario:
        st.write('For the stated scenario, consider what the leading category or tied categories mean for the management question, rather than assuming the most common outcome is the most desirable.')

    st.markdown('**2. Distribution and relative importance of categories**')
    st.write(f'There are {k:,} observed categories. The bar and pie charts show how the sample is distributed across them.')
    if k > 1 and top.Count != bottom.Count:
        least = table.loc[table['Count'].eq(bottom.Count), 'Category'].tolist()
        st.write(f'The least frequent category or categories ({", ".join(map(str, least))}) account for {bottom.Percentage:.1f}% each. The gap between the largest and smallest shares is {top.Percentage-bottom.Percentage:.1f} percentage points.')
        if k > 2:
            st.write(f'The two largest categories together account for {ranked.iloc[:2]["Percentage"].sum():.1f}% of the sample.')
        st.write('Smaller groups may still be important if their outcomes are costly, risky or strategically significant.')
    elif k > 1:
        st.write('The observed distribution is evenly balanced across categories.')
    if match:
        st.write(f'In this context, use the relative shares to {match[1]}.')

    st.markdown('**3. Confidence in the estimated proportions**')
    selected = table.loc[table['Count'].eq(maximum)].index
    for i in selected[:5]:
        row = ci.loc[i]
        st.write(f'{row["Category"]}: observed share {table.loc[i, "Percentage"]:.1f}%; estimated 95% confidence interval {row["Lower 95% limit"]:.1f}% to {row["Upper 95% limit"]:.1f}%.')
    if len(selected) > 5:
        st.write('See Tables for confidence intervals for the remaining tied categories.')
    st.write('These intervals indicate uncertainty about the population shares. Wider intervals indicate less precise estimates. They are individual intervals, not a formal test of differences between categories.')

    st.markdown('**4. Data coverage and interpretation cautions**')
    excluded = len(df)-n
    st.write(f'The analysis uses {n:,} valid observations; {excluded:,} rows were excluded because the selected value was missing or blank.')
    if n < 30:
        st.write('The sample is relatively small, so the observed percentages may be unstable.')
    if excluded:
        st.write('Missing responses may bias the profile if they differ systematically from valid responses.')
    st.write('Check that categories are consistently coded, observations are independent and the sample represents the population of interest. Unobserved categories are not necessarily absent from the population. The profile alone does not establish causes or trends.')

    st.markdown('**Management Takeaway**')
    action = match[1] if match else 'compare category shares with relevant targets and decide which groups warrant attention'
    prefix = 'For the supplied scenario, use' if scenario else 'Use'
    st.write(f'{prefix} the observed category frequencies and percentages to {action}. Consider confidence intervals, business impact and data quality before making decisions.')

elif view == 'Metrics':
    st.markdown('<h3 style="font-size: 20pt;">Categorical data profile</h3>', unsafe_allow_html=True)
    # st.subheader('Categorical data profile')
    from html import escape
    rows = [
        (('Modal category', ', '.join(modes) if modes else 'No distinct mode — all categories equally frequent'),
         ('Sample size (n)', f'{n:,}')),
        (('Modal frequency count', f'{maximum:,}' if modes else 'N/A'),
         ('Modal % of sample', f'{maximum/n:.2%}' if modes else 'N/A')),
    ]
    cell_style = ('border:1px solid #b8b8b8; padding:7px 4px; '
                  'text-align:center; vertical-align:middle; overflow-wrap:anywhere;')
    def cell(value, heading=False):
        tag = 'th' if heading else 'td'
        weight = '700' if heading else '400'
        return (f'<{tag} style="{cell_style} font-weight:{weight};">'
                f'{escape(str(value))}</{tag}>')

    html = ['<div style="width:100%; overflow-x:auto;">',
            '<table aria-label="Categorical data profile" style="border-collapse:collapse; '
            'table-layout:fixed; width:100%; font-size:14px; margin-bottom:8px;">',
            '<colgroup>' + '<col style="width:50%;">' * 2 + '</colgroup><tbody>']
    for left, right in rows:
        html.append('<tr>' + cell(left[0], True) + cell(right[0], True) + '</tr>')
        html.append('<tr>' + cell(left[1]) + cell(right[1]) + '</tr>')
    html.append('</tbody></table></div>')
    st.markdown(''.join(html), unsafe_allow_html=True)
    if len(modes)>1:
        st.caption('Tied modes: frequency and percentage apply to each modal category individually.')
elif view == 'Tables':
    st.markdown('<h3 style="font-size: 20pt;">Categorical frequency table</h3>', unsafe_allow_html=True)
    # st.subheader('Categorical frequency table')
    output = pd.concat([table, pd.DataFrame([{'Category':'Total','Count':n,'Percentage':100.}])], ignore_index=True)
    def highlight(row):
        if row.name < len(table) and bool(mask.iloc[row.name]):
            return ['background-color: #fff4bf; color: #332b12; font-weight: bold']*len(row)
        return ['font-weight: bold' if row.name == len(table) else '']*len(row)
    shared_table_styles = [
        {'selector': '', 'props': [('border-collapse', 'collapse'), ('width', '80%'), ('table-layout', 'fixed'), ('min-width', '0'), ('max-width', '100%')]},
        {'selector': 'td, th', 'props': [('border', '1px solid #aaa'), ('padding', '4px'), ('overflow-wrap', 'anywhere'), ('white-space', 'normal')]},
        # {'selector': 'th', 'props': [('white-space', 'normal'), ('overflow-wrap', 'anywhere'), ('text-overflow', 'clip'), ('height', 'auto')]},
        {'selector': 'th', 'props': [('white-space', 'nowrap'), ('font-weight', 'bold')]},
        {'selector': 'th.col0, td.col0', 'props': [('width', '38%')]},
        {'selector': 'th.col1, td.col1', 'props': [('width', '24%'), ('white-space', 'nowrap')]},
        {'selector': 'th.col2, td.col2', 'props': [('width', '38%'), ('white-space', 'nowrap'), ('overflow-wrap', 'normal')]},
    ]
    styled = output.style.apply(highlight, axis=1).format({'Count':'{:,}', 'Percentage':'{:.2f}%'}).hide(axis='index').set_table_styles(shared_table_styles)
    # Escape spreadsheet text before embedding the static styled table.
    styled = styled.format(escape='html', subset=['Category'])
    st.markdown(styled.to_html(), unsafe_allow_html=True)
    st.caption('Percentages use valid observations only. Yellow identifies modal categories.')
    st.download_button('Download frequency table (CSV)', output.to_csv(index=False).encode('utf-8-sig'), 'categorical_frequency.csv', 'text/csv')
    st.markdown('<h3 style="font-size: 20pt;">95% confidence intervals</h3>', unsafe_allow_html=True)
    # st.subheader('95% confidence intervals by category')
    # Keep the frequency table compact; widen only the confidence interval table.
    ci_table_styles = [
        {'selector': '', 'props': [('border-collapse', 'collapse'), ('width', 'auto'), ('table-layout', 'fixed'), ('min-width', '350px')]},
        {'selector': 'td, th', 'props': [('border', '1px solid #aaa'), ('padding', '4px'), ('overflow-wrap', 'anywhere')]},
        {'selector': 'th.col0, td.col0', 'props': [('width', '90px')]},
        {'selector': 'th.col1, td.col1, th.col2, td.col2', 'props': [('width', '130px')]},
        {'selector': 'th.col1, th.col2', 'props': [('white-space', 'nowrap'), ('overflow-wrap', 'normal'), ('text-overflow', 'clip')]},
    ]
    ci_styled = (ci.style.hide(axis='index')
                 .apply(highlight, axis=1)
                 .format({'Lower 95% limit': '{:.2f}%', 'Upper 95% limit': '{:.2f}%'})
                 .format(escape='html', subset=['Category'])
                 .set_table_styles(ci_table_styles))
    st.markdown('<div style="overflow-x:auto; max-width:100%">' + ci_styled.to_html() + '</div>', unsafe_allow_html=True)
    st.caption('Individual Wilson 95% confidence intervals for population proportions; assumes independent, representative observations. These are not simultaneous confidence intervals.')
else:
    st.markdown('<h3 style="font-size: 20pt;">Percentage bar chart</h3>', unsafe_allow_html=True)
    # st.subheader('Percentage bar chart')
    fig, fig2 = charts(table, variable)
    st.pyplot(fig); plt.close(fig)
    st.markdown('<h3 style="font-size: 20pt;">Percentage pie chart</h3>', unsafe_allow_html=True)
    # st.subheader('Percentage pie chart')
    st.pyplot(fig2); plt.close(fig2)
    st.caption('The pie legend lists every category, count and percentage. Small slices may omit internal labels to avoid overlap.')

    st.markdown('<h3 style="font-size: 20pt;">95% confidence intervals</h3>', unsafe_allow_html=True)
    # st.subheader('95% confidence intervals by category')
    fig3 = confidence_chart(ci)
    st.pyplot(fig3); plt.close(fig3)
    st.caption('Thin grey lines show the 0%–100% scale. Thick dark blue intervals and square brackets show individual Wilson 95% confidence limits, not simultaneous intervals.')
