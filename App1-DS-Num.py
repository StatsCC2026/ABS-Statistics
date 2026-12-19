"""Statistics for Managers — run with: python -m streamlit run App1-DS-Num.py
Install: python -m pip install streamlit pandas numpy openpyxl matplotlib scipy
"""
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.stats import t

from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(
        "Launch this app with: "
        "python -m streamlit run App1.py"
    )

st.set_page_config(page_title='X-Static: Statistics for Managers', layout='centered')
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
    return pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine='openpyxl')

def frequency(x, bins):
    counts, edges = np.histogram(x, bins=bins)
    pct = counts / len(x) * 100
    labels = [f'[{a:.3f}, {b:.3f}{"]" if i == len(counts)-1 else ")"}'
              for i, (a,b) in enumerate(zip(edges[:-1], edges[1:]))]
    table = pd.DataFrame({'Class interval': labels, 'Frequency': counts,
                          'Percent': pct, 'Cumulative %': np.cumsum(pct)})
    return table, edges

st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
# st.title('X-Static: Statistics for Managers')
st.markdown('<h3 style="font-size: 20pt; color: maroon;">Descriptive Statistics:<br>Numerical Data</h3>', unsafe_allow_html=True)
# st.subheader('Descriptive Statistics: Numerical Data')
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
scenario = st.text_area('Scenario', max_chars=300, height=100,
                        placeholder='e.g. Daily waiting times (minutes) at a customer service desk.',
                        help='Optional: describe the business context, units or purpose (maximum 150 characters).',
                        key='scenario_input').strip()
key = (raw, sheet, variable, scenario)
if st.button('Analyse Data', type='primary', use_container_width=True):
    st.session_state['analysed'] = key
if st.session_state.get('analysed') != key:
    st.info('Select Analyse Data to generate results.')
    st.stop()
n = len(x)
# Two-sided 95% Student t confidence interval for the population mean.
ci_mean = float(x.mean())
ci_low = ci_high = np.nan
if n >= 2:
    margin = t.ppf(0.975, df=n - 1) * x.std(ddof=1) / np.sqrt(n)
    ci_low, ci_high = ci_mean - margin, ci_mean + margin
ci_valid = np.isfinite(ci_low) and np.isfinite(ci_high)
st.caption(f'{variable} | Valid observations: {n:,} | Excluded: {len(df)-n:,}')
view = st.radio('Output options', ['Metrics', 'Tables', 'Visuals', 'Interpretation'], horizontal=True, label_visibility='collapsed')

def fmt(v):
    return f'{v:,.4f}' if pd.notna(v) and np.isfinite(v) else 'N/A'

if view == 'Interpretation':
    import re
    st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
    # st.subheader('Management interpretation')
    # Prioritise user-supplied context, then fall back to the column heading.
    def words(value):
        return re.sub(r'[^a-z0-9]+', ' ', re.sub(r'([a-z])([A-Z])', r'\1 \2', str(value)).lower())

    contexts = [
        (r'\b(wait|waiting|duration|delivery time|lead time|response time|processing time)\b', 'time or service performance', 'review service delays and unusually long times'),
        (r'\b(sales|revenue|turnover|income|profit|earnings)\b', 'financial or commercial performance', 'compare performance with budgets or targets and investigate unusually high or low results'),
        (r'\b(cost|costs|expense|expenses|price|prices|spend|expenditure)\b', 'cost or pricing', 'review cost or price variability against relevant budgets and benchmarks'),
        (r'\b(stock|inventory|demand|quantity|units|volume|orders)\b', 'operational volumes or inventory', 'use the observed variability when reviewing capacity and stock planning'),
        (r'\b(score|scores|rating|ratings|satisfaction|marks)\b', 'scores or ratings', 'compare results with the relevant scoring scale and investigate low or unusual scores'),
        (r'\b(salary|salaries|wage|wages|pay)\b', 'employee remuneration', 'review pay variation across comparable roles and grades'),
        (r'\b(age|ages)\b', 'age profile', 'consider whether different age groups have different needs'),
        (r'\b(weight|height|length|temperature|distance)\b', 'physical measurements', 'compare measurements with applicable specifications or tolerances'),
    ]
    name = words(variable)
    def find_context(value):
        return next(((label, action) for pattern, label, action in contexts
                     if re.search(pattern, words(value))), None)

    scenario_match = find_context(scenario) if scenario else None
    match = scenario_match or find_context(variable)
    identifier = bool(re.search(r'\b(id|identifier|postcode|zip|code|serial)\b', name))
    if identifier:
        st.warning('The heading suggests an identifier or code. If so, averages and spread may have no meaningful management interpretation.')
        match = None
    st.write(f'Variable: {variable} | Worksheet: {sheet}.')
    if scenario:
        st.markdown('**Scenario supplied by the user**')
        st.text(scenario)
        if scenario_match and not identifier:
            st.write(f'The scenario suggests a focus on {scenario_match[0]}. The findings below are interpreted in that context.')
        elif match and not identifier:
            st.write(f'The variable heading suggests {match[0]}; consider this alongside the supplied scenario.')
        else:
            st.write('Use the supplied scenario to establish the meaning, units and purpose of the observations when reading the findings below.')
    elif match:
        st.write(f'The heading suggests a measure of {match[0]}. This context is inferred, not confirmed; check the actual definition and units.')
    else:
        st.write('The heading does not establish a reliable business meaning. Confirm the definition, units and what each observation represents before applying these findings.')
    mean, median, sd = x.mean(), x.median(), x.std(ddof=1)
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    skew = x.skew() if n >= 3 and x.nunique() > 1 else np.nan
    low = int((x < q1 - 1.5 * iqr).sum())
    high = int((x > q3 + 1.5 * iqr).sum())
    st.markdown('**1. Typical value (central location)**')
    st.write(f'The average is {fmt(mean)} and the median is {fmt(median)}. The median divides the ordered observations into two halves and is less affected by extreme values.')
    if scenario and not identifier:
        st.write(f'For the stated scenario, use {fmt(median)} as the midpoint of the observed values and {fmt(mean)} as the average for comparison with any relevant target.')
    counts = x.value_counts()
    modes = counts[counts == counts.max()].index
    if counts.max() > 1:
        st.write(f'The most frequently occurring value is {fmt(modes[0])}.' if len(modes) == 1 else f'There are {len(modes)} equally frequent modal values; no single value dominates by frequency.')
    else:
        st.write('No value repeats, so there is no observed mode.')
    st.markdown('**2. Variability and consistency**')
    st.write(f'Values range from {fmt(x.min())} to {fmt(x.max())}. The middle half lies between {fmt(q1)} and {fmt(q3)} (a span of {fmt(iqr)}).')
    if n >= 2:
        st.write(f'The standard deviation is {fmt(sd)}, indicating the scale of variation around the average. ' + ('All recorded values are identical.' if x.nunique() == 1 else 'Compare this spread with business tolerances or comparable groups before judging whether it is large or small.'))
    else:
        st.write('One observation is insufficient to estimate sample standard deviation.')
    if scenario_match and not identifier:
        st.write(f'In this scenario, use the observed spread to {scenario_match[1]}.')
    st.markdown('**3. Skewness and histogram shape**')
    default_bins = 1 if x.nunique() == 1 else min(30, max(2, int(np.ceil(np.log2(n)+1))))
    bins = int(st.session_state.get(f'bins_{sheet}_{variable}', default_bins))
    hist, edges = np.histogram(x, bins=bins)
    if np.isfinite(skew):
        shape = ('right-skewed, suggesting a tail towards higher values' if skew > 0.5 else 'left-skewed, suggesting a tail towards lower values' if skew < -0.5 else 'relatively balanced in terms of skewness')
        st.write(f'The skewness coefficient is {fmt(skew)}. The distribution is {shape}. These are descriptive guidelines, not a test of normality.')
        if abs(skew) > 0.5:
            st.write('The median may be a more useful indicator of a typical observation, while the mean remains useful for totals and planning.')
    else:
        st.write('Skewness cannot be meaningfully estimated from these data.')
    if x.nunique() == 1:
        st.write('The histogram shows all observations at one value.')
    else:
        peak = int(hist.argmax())
        ties = int((hist == hist.max()).sum())
        st.write(f'Using {bins} histogram intervals, ' + (f'the busiest interval is {fmt(edges[peak])} to {fmt(edges[peak+1])}, containing {hist[peak]/n:.1%} of observations.' if ties == 1 else f'{ties} intervals share the highest frequency.'))
        if bins >= 3 and n >= 10:
            peaks = [i for i in range(bins) if hist[i] > 0 and hist[i] > (hist[i-1] if i else 0) and hist[i] > (hist[i+1] if i < bins-1 else 0)]
            if len(peaks) >= 2:
                st.write('Several local peaks appear in the grouped histogram; these may reflect different groups or random variation.')
        st.write('Histogram appearance depends on the number of intervals; inspect Visuals before concluding that the distribution has a particular shape.')
    st.markdown('**4. Unusual observations and data coverage**')
    st.write(f'There are {low+high:,} potential outliers ({(low+high)/n:.1%}): {low:,} unusually low and {high:,} unusually high, using the 1.5 × IQR rule. ' + ('Investigate their causes rather than automatically deleting them.' if low+high else 'No observations are flagged by this rule; this does not guarantee that all values are correct.'))
    excluded = len(df)-n
    st.write(f'The analysis uses {n:,} valid observations; {excluded:,} rows were excluded because the selected value was missing or invalid. All valid values, including potential outliers, are retained.')
    st.markdown('**5. Confidence and limitations**')
    if ci_valid:
        st.write(f'The estimated 95% confidence interval for the population mean is {fmt(ci_low)} to {fmt(ci_high)}. It describes uncertainty about the mean, not the range of individual observations.')
    else:
        st.write('A 95% confidence interval for the mean is unavailable.')
    if n < 30:
        st.write('The sample is relatively small; the profile may be unstable and the confidence interval is sensitive to non-normality.')
    if excluded:
        st.write('Missing or invalid observations may bias the findings if they differ systematically from those retained.')
    st.write('Check representativeness, independence, measurement accuracy and relevant business benchmarks. The analysis does not establish causes, trends or whether performance is satisfactory.')
    st.markdown('**Management Takeaway**')
    action = match[1] if match else 'compare the typical value and variability with relevant management targets'
    if identifier:
        st.write('Confirm that this variable is a genuine quantitative measure rather than a code before using these statistics for decisions.')
    else:
        prefix = 'For the supplied scenario, use' if scenario else 'Use'
        st.write(f'{prefix} the observed typical value and spread to {action}, investigate unusual results where present, and verify data quality before making decisions.')

elif view == 'Metrics':
    st.markdown('<h3 style="font-size: 20pt;">Numeric data profile</h3>', unsafe_allow_html=True)
    # st.subheader('Descriptive measures')
    counts = x.value_counts()
    modes = counts[counts == counts.max()].index.sort_values()
    if counts.max() == 1:
        mode_text = 'No mode'
    elif len(modes) == 1:
        mode_text = fmt(modes[0])
    else:
        mode_text = f'{len(modes)} modes'

    q1 = x.quantile(0.25, interpolation='linear')
    q3 = x.quantile(0.75, interpolation='linear')
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((x < lower) | (x > upper)).sum())

    # Bordered metrics table: six grid columns allow both two- and
    # three-column rows to share a single aligned table.
    from html import escape
    rows = [
        (('Mean', fmt(x.mean())), ('Std dev', fmt(x.std(ddof=1)))),
        (('Median', fmt(x.median())), ('Mode', mode_text)),
        (('Skewness Coefficient', fmt(x.skew() if n >= 3 and x.nunique() > 1 else np.nan)), ('Sample size (n)', f'{n:,}')),
        (('Max', fmt(x.max())), ('Min', fmt(x.min()))),
        (('Q1 (Lower quartile)', fmt(q1)), ('Q3 (Upper quartile)', fmt(q3))),
    ]
    cell_style = ('border:1px solid #b8b8b8; padding:7px 4px; '
                  'text-align:center; vertical-align:middle; overflow-wrap:anywhere;')
    def cell(value, span, heading=False):
        tag = 'th' if heading else 'td'
        weight = '700' if heading else '400'
        return (f'<{tag} colspan="{span}" style="{cell_style} font-weight:{weight};">'
                f'{escape(str(value))}</{tag}>')

    html = ['<div style="width:100%; overflow-x:auto;">',
            '<table aria-label="Descriptive measures" style="border-collapse:collapse; '
            'table-layout:fixed; width:100%; font-size:14px; margin-bottom:8px;">',
            '<colgroup>' + '<col style="width:16.6667%;">' * 6 + '</colgroup><tbody>']
    for left, right in rows:
        html.append('<tr>' + cell(left[0], 3, True) + cell(right[0], 3, True) + '</tr>')
        html.append('<tr>' + cell(left[1], 3) + cell(right[1], 3) + '</tr>')
    html.append('<tr>' + cell('Outliers?', 3, True) + cell('Yes' if outlier_count else 'No', 3) + '</tr>')
    html.append('<tr>' + cell('95% Confidence Interval', 2, True) +
                cell('Lower limit', 2, True) + cell('Upper limit', 2, True) + '</tr>')
    html.append('<tr>' + cell('', 2) + cell(fmt(ci_low), 2) + cell(fmt(ci_high), 2) + '</tr>')
    html.append('</tbody></table></div>')
    st.markdown(''.join(html), unsafe_allow_html=True)
    st.caption('Student t interval: sample mean ± t critical × sample standard error. '
               'Requires at least two observations; assumes independent, representative '
               'observations and approximate normality for small samples.')
    if counts.max() > 1 and len(modes) > 1:
        with st.expander('View all tied modes'):
            st.write(', '.join(fmt(v) for v in modes))
    st.markdown('**Method of outlier identification: 1.5 × IQR rule**')
    st.write('IQR = Q3 − Q1. Observations below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR are potential outliers.')
    st.write(f'IQR: {fmt(iqr)} | Lower fence: {fmt(lower)} | Upper fence: {fmt(upper)}')
    st.write(f'Potential outliers: {outlier_count:,} of {n:,}. All valid observations are retained.')
    st.caption('Sample standard deviation (n − 1 denominator). Adjusted Fisher–Pearson sample skewness. Skewness requires at least three observations and nonzero variation. Quartiles use linear interpolation. Mode is reported only when a value repeats.')
else:
    default_bins = 1 if x.nunique() == 1 else min(30, max(2, int(np.ceil(np.log2(n)+1))))
    bins = st.number_input('Number of class intervals', min_value=1, max_value=50, value=default_bins, step=1, key=f'bins_{sheet}_{variable}')
    table, edges = frequency(x, int(bins))
    if view == 'Tables':
        st.markdown('<h3 style="font-size: 19pt;">Numeric frequency distribution</h3>', unsafe_allow_html=True)
        # st.subheader('Grouped numeric frequency distribution')
        total = pd.DataFrame([{'Class interval':'Total','Frequency':n,'Percent':100.,'Cumulative %':100.}])
        output = pd.concat([table,total], ignore_index=True)
        # Compact static table: heading length plus five character spaces.
        # Exclude the Total row when identifying the modal class(es).
        from html import escape
        modal_frequency = table['Frequency'].max()
        headings = list(output.columns)
        widths = [21, 8, 9, 9]
        # widths = [len(heading) + 5 for heading in headings]
        html = ['<div style="overflow-x:auto; max-width:100%;">',
                '<table style="border-collapse:collapse; table-layout:fixed; '
                'width:max-content; font-family:monospace; font-size:13px;">',
                '<colgroup>']
        html.extend(f'<col style="width:{width}ch;">' for width in widths)
        html.append('</colgroup><thead><tr>')
        cell_style = 'border:1px solid #b8b8b8; padding:6px 1ch; box-sizing:border-box; overflow-wrap:anywhere;'

        display_headings = {
            'Class interval': 'Class interval', 'Frequency': 'Count', 'Percent': '   % ', 'Cumulative %': 'Cum %'
        }
        for heading in headings:
            label = display_headings.get(heading, heading)
            html.append(f'<th style="{cell_style} font-weight:700; white-space:nowrap; text-align:left;">{escape(label)}</th>')
        # for heading in headings:
        #     html.append(f'<th style="{cell_style} font-weight:700; white-space:nowrap; text-align:left;">{escape(heading)}</th>')
        html.append('</tr></thead><tbody>')
        for i, row in output.iterrows():
            is_modal = i < len(table) and row['Frequency'] == modal_frequency
            highlight = 'background-color:#d9f2d9; color:#17351c;' if is_modal else ''
            html.append('<tr>')
            for j, heading in enumerate(headings):
                value = row[heading]
                display = str(value) if j == 0 else f'{int(value):,}' if j == 1 else f'{value:.2f}'
                align = 'left' if j == 0 else 'right'
                html.append(f'<td style="{cell_style} {highlight} text-align:{align};">{escape(display)}</td>')
            html.append('</tr>')
        html.append('</tbody></table></div>')
        st.markdown(''.join(html), unsafe_allow_html=True)
        st.caption('Intervals include the lower bound and exclude the upper bound, except the final interval, which includes both.')
        st.download_button('Download frequency table (CSV)', output.to_csv(index=False).encode('utf-8'), 'frequency.csv', 'text/csv')
    else:
        st.markdown('<h3 style="font-size: 20pt;">Histogram</h3>', unsafe_allow_html=True)
        # st.subheader('Histogram')
        fig, ax = plt.subplots(figsize=(6,4), layout='constrained')
        ax.hist(x, bins=edges, color='#5186ba', edgecolor='white')
        ax.set(xlabel=str(variable), ylabel='Frequency')
        st.pyplot(fig); plt.close(fig)
        st.markdown('<h3 style="font-size: 20pt;">Box plot</h3>', unsafe_allow_html=True)
        # st.subheader('Box plot')
        fig, ax = plt.subplots(figsize=(6,2.5), layout='constrained')
        ax.boxplot(x, vert=False, patch_artist=True, boxprops={'facecolor':'#b9d6ec'}, medianprops={'color':'#173b60'})
        if ci_valid:
            ax.errorbar(ci_mean, 0.8275, xerr=[[ci_mean - ci_low], [ci_high - ci_mean]],
                        fmt='D', color='#b42318', ecolor='#b42318',
                        markersize=3, elinewidth=1, capsize=8, capthick=1,
                        zorder=10, label='Mean and 95% confidence interval')
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28),
                      fontsize=9, frameon=False)
        ax.set_xlabel(str(variable)); ax.set_yticks([])
        st.pyplot(fig); plt.close(fig)
        if ci_valid:
            st.caption(f'Red diamond: sample mean ({fmt(ci_mean)}). '
                       f'Red capped line: 95% confidence interval '
                       f'({fmt(ci_low)} to {fmt(ci_high)}). '
                       'The interval estimates the population mean, not the spread of individual data values.')
        else:
            st.caption('95% confidence interval unavailable; at least two valid observations are required.')
        st.caption('Whiskers extend to the most extreme observations within 1.5 × IQR; points beyond are potential outliers.')
