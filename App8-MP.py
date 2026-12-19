"""X-Static: Statistics for Managers – matched pairs (paired t-test).
Install: python -m pip install streamlit pandas numpy scipy matplotlib openpyxl
Run: python -m streamlit run App8-MPw.py
Mobile LAN: append --server.address 0.0.0.0 and open the Network URL on your phone.
"""
import io
import hashlib
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from html import escape


def calculate(a, b, direction, alpha, mu0=0.0):
    d = a-b
    n = len(d)
    m1,m2 = np.mean(a),np.mean(b)
    s1,s2 = np.std(a,ddof=1),np.std(b,ddof=1)
    md,sd = np.mean(d),np.std(d,ddof=1)
    se = sd/np.sqrt(n)
    if not np.isfinite(se) or se <= 0:
        raise ValueError('The standard deviation of paired differences is zero or invalid; the t-test cannot be computed.')
    df = n-1
    t = (md-mu0)/se
    if not np.isfinite(t):
        raise ValueError('The t-statistic is not finite.')
    p = {'greater': lambda: stats.t.sf(t,df), 'less': lambda: stats.t.cdf(t,df),
         'two-sided': lambda: 2*stats.t.sf(abs(t),df)}[direction]()
    c = stats.t.isf(alpha/2 if direction=='two-sided' else alpha,df)
    return m1,m2,s1,s2,md,sd,df,t,p,c


def pformat(p):
    return '< 1e-300' if p == 0 else (f'{p:.3e}' if p < .0001 else f'{p:.6f}'.rstrip('0').rstrip('.'))

def graph(r):
    t, df, d, cs = r['t'], r['df'], r['direction'], r['critical']
    # Keep the central distribution readable even for extreme statistics.
    limit = max(5., 1.18*max(abs(c) for c in cs))
    limit = min(limit, 1e6)
    shown = np.clip(t, -limit*.98, limit*.98)
    grid = np.unique(np.r_[np.linspace(-limit,limit,2401), cs,
                          np.clip([t,-abs(t),abs(t)],-limit,limit)])
    y = stats.t.pdf(grid,df)
    if d == 'less':
        reject, parea = grid<=cs[0], grid<=t
        bounds = [t]
    elif d == 'greater':
        reject, parea = grid>=cs[0], grid>=t
        bounds = [t]
    else:
        reject, parea = (grid<=cs[0])|(grid>=cs[1]), abs(grid)>=abs(t)
        bounds = [-abs(t),abs(t)]
    fig, ax = plt.subplots(figsize=(6,4.7), layout='constrained')
    peak = stats.t.pdf(0,df)
    ax.fill_between(grid,0,y,color='#dceee3')
    ax.fill_between(grid,0,y,where=reject,color='#f2a29a')
    ax.fill_between(grid,0,y,where=parea,facecolor='none',edgecolor='#245ca5',hatch='////',linewidth=0.0)
    ax.plot(grid,y,color='#20354b',lw=1.6)
    for c in cs:
        ax.axvline(c,color='#b43b36',ls='--',lw=1.2)
    ax.axvline(shown,color='#174f99',lw=1.7)
    ax.plot(shown,0,'v',color='#174f99',clip_on=False)
    suffix = ' (off scale)' if abs(t)>limit*.98 else ''
    ax.annotate(f't-stat = {t:.4g}{suffix}',xy=(shown,0),xytext=(.5,-.16),
                textcoords='axes fraction',ha='center',color='#174f99',fontsize=10,
                arrowprops=dict(arrowstyle='->',color='#174f99'))
    # Label the non-rejection region using a point inside it.
    center = 0. if d=='two-sided' else (max(0.,cs[0]+.5) if d=='less' else min(0.,cs[0]-.5))
    ax.annotate('Non-rejection of H₀',xy=(center,stats.t.pdf(center,df)*.65),
                xytext=(.5,.96),textcoords='axes fraction',ha='center',fontsize=10,
                arrowprops=dict(arrowstyle='->',color='#35724c'),color='#235d3a')
    for i,b in enumerate(bounds):
        side = -1 if (d=='less' or (d=='two-sided' and i==0)) else 1
        target = float(np.clip(b+side*.35,-limit*.98,limit*.98))
        ax.annotate(('p = '+pformat(r['p'])) if i==0 else 'Other p-value tail',
                    xy=(target,stats.t.pdf(target,df)*.5),
                    xytext=(.04 if side<0 else .96,.67 if i==0 else .48),
                    textcoords='axes fraction',ha='left' if side<0 else 'right',
                    fontsize=9,color='#174f99',arrowprops=dict(arrowstyle='->',color='#174f99'))
    ax.set(xlim=(-limit,limit),ylim=(0,peak*1.28),ylabel='Density',title=f'Student’s t-distribution (df = {df})')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[Patch(facecolor='#dceee3',label='Non-rejection region'),
                       Patch(facecolor='#f2a29a',label='Rejection region'),
                       Patch(facecolor='white',edgecolor='#245ca5',hatch='////',label='p-value area')],
              loc='upper center',bbox_to_anchor=(.5,-.25),fontsize=9,ncol=1,frameon=False)
    return fig

def distribution(df,t,p,c,direction):
    critical = (-c,c) if direction=='two-sided' else (c if direction=='greater' else -c,)
    return graph(dict(df=df,t=t,p=p,direction=direction,critical=critical))


# Shared table styling matches the other X-Static statistical analysis apps.
CELL_STYLE = ('border:1px solid #b8b8b8; padding:7px 4px; '
              'text-align:center; vertical-align:middle; overflow-wrap:anywhere;')


def cell(value, heading=False, span=1, extra=''):
    tag = 'th' if heading else 'td'
    weight = '700' if heading else '400'
    return (f'<{tag} colspan="{span}" style="{CELL_STYLE} font-weight:{weight}; {extra}">'
            f'{escape(str(value))}</{tag}>')


def row(*cells):
    return '<tr>' + ''.join(cells) + '</tr>'


def table_html(label, rows, widths):
    columns = ''.join(f'<col style="width:{w}%;">' for w in widths)
    return ('<div style="width:100%; overflow-x:auto;">'
            f'<table aria-label="{escape(label)}" style="border-collapse:collapse; '
            'min-width:0; table-layout:fixed; width:100%; font-size:14px; margin-bottom:8px;">'
            '<colgroup>' + columns + '</colgroup><tbody>'
            + ''.join(rows) + '</tbody></table></div>')


def sample_table(g1, g2, m1, m2, s1, s2, md, sd, n):
    return table_html('Sample evidence', [
        row(*(cell(h, True) for h in ('Group', 'Sample mean', 'Sample std dev', 'Sample size (n)'))),
        row(cell(g1), cell(f'{m1:.8g}'), cell(f'{s1:.8g}'), cell(f'{n:,}')),
        row(cell(g2), cell(f'{m2:.8g}'), cell(f'{s2:.8g}'), cell(f'{n:,}')),
        row(cell('Difference'), cell(f'{md:.8g}'), cell(f'{sd:.8g}'), cell(f'{n:,}')),
    ], [28, 24, 24, 24])


def main():
    import streamlit as st
    st.set_page_config(page_title='X-Static: Statistics for Managers', layout='centered')
    # Scope the fixed bottom navigation to this app's output selector only.
    st.markdown('''<style>
    .block-container {max-width: 760px; padding-top: 2rem; padding-bottom: 7rem;}
    .st-key-mp_output_nav div[data-testid="stRadio"] {position: fixed; bottom: 0; left: 0; right: 0; z-index: 999; background: var(--background-color, white); padding: 12px 16px max(18px, env(safe-area-inset-bottom)); border-top: 1px solid #aaa;}
    .st-key-mp_output_nav div[data-testid="stRadio"] [role="radiogroup"] {justify-content: space-around; gap: 4px; max-width: 760px; margin: auto; flex-wrap: nowrap;}
    @media (max-width: 480px) {
     .st-key-mp_output_nav div[data-testid="stRadio"] {padding-left: 4px; padding-right: 4px;}
     .st-key-mp_output_nav div[data-testid="stRadio"] [role="radiogroup"] label {margin: 0; gap: 3px;}
     .st-key-mp_output_nav div[data-testid="stRadio"] [role="radiogroup"] label p {font-size: 12px;}
    }
    </style>''', unsafe_allow_html=True)

    @st.cache_data
    def sheets(raw):
        with pd.ExcelFile(io.BytesIO(raw), engine='openpyxl') as book:
            return book.sheet_names

    @st.cache_data
    def read_sheet(raw, sheet):
        return pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine='openpyxl')

    st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-size: 20pt; color: maroon;">Hypothesis Test:<br>Matched Pairs</h3>', unsafe_allow_html=True)
    st.caption('Paired samples t-test • Mean of within-pair differences')
    upload = st.file_uploader('1. Select an Excel file', type=['xlsx','xlsm'], key='mp_file')
    if upload is None:
        st.session_state.pop('mp_result', None)
        st.info('Choose a workbook with column headings in the first row.')
        return
    raw = upload.getvalue()
    with st.expander('Input and test settings', expanded='mp_result' not in st.session_state):
        try:
            sheet = st.selectbox('2. Select worksheet', sheets(raw), key='mp_sheet')
            data = read_sheet(raw, sheet)
        except Exception as exc:
            st.error(f'Unable to read workbook: {exc}')
            return
        nums = data.select_dtypes(include='number').columns.tolist()
        if len(nums) < 2:
            st.warning('At least two numeric columns are required.')
            return
        context = (hashlib.sha256(raw).hexdigest(), sheet)
        widget_context = hashlib.sha256(repr(context).encode()).hexdigest()
        st.caption('Each worksheet row must contain one matched pair. Do not select an ID column as a measurement.')
        g1 = st.selectbox('3a. Sample 1 (μ₁) – select numerical variable', nums,
                          index=None, key='mp_g1_'+widget_context)
        if g1 is None:
            return
        g2 = st.selectbox('3b. Sample 2 (μ₂) – select numerical variable', [c for c in nums if c!=g1],
                          index=None, key='mp_g2_'+widget_context+repr(g1))
        if g2 is None:
            return
        st.info(f'Paired difference (d) = {g1} − {g2}')
        mu0 = st.number_input('4. Hypothesised mean difference (μd₀)', value=0.0,
                              format='%.8g', key='mp_mu0')
        scenario = st.text_area('Scenario', max_chars=300, height=100,
                                placeholder='e.g. Compare customer waiting times before and after a process change.',
                                help='Optional: describe the business context, units or purpose (maximum 300 characters).',
                                key='mp_scenario').strip()
        labels = {
            'less': f'One-tailed lower: Is the mean difference less than {mu0:g}?',
            'two-sided': f'Two-tailed: Is the mean difference different from {mu0:g}?',
            'greater': f'One-tailed upper: Is the mean difference greater than {mu0:g}?',
        }
        direction = st.selectbox('5. Select the test direction (management question)', list(labels),
                                 format_func=lambda d: labels[d], index=None,
                                 key='mp_direction_'+widget_context+repr((g1,g2)))
        if direction is None:
            return
        h0,h1 = {'less': ('≥','<'), 'greater': ('≤','>'), 'two-sided': ('=','≠')}[direction]
        title = {'less':'Lower-tailed test – Matched Pairs',
                 'greater':'Upper-tailed test – Matched Pairs',
                 'two-sided':'Two-tailed test – Matched Pairs'}[direction]
        hypothesis_text = (f'<strong>H₀: μ<sub>d</sub> {escape(h0)} {mu0:g}</strong><br>'
                           f'<strong>H₁: μ<sub>d</sub> {escape(h1)} {mu0:g}</strong>')
        st.markdown(f'<p style="font-size: 14pt; color: maroon;">{title}</p>', unsafe_allow_html=True)
        st.write(f'**Sample 1 (μ₁):** {g1}  |  **Sample 2 (μ₂):** {g2}')
        st.markdown('<strong>Mean difference: μ<sub>d</sub> = μ₁ − μ₂</strong>', unsafe_allow_html=True)
        st.markdown(hypothesis_text, unsafe_allow_html=True)
        alpha = st.number_input('6. Level of significance (%)', min_value=.1, max_value=25.,
                                value=5., step=.5, format='%.2f', key='mp_alpha')/100
        signature = (context,g1,g2,direction,alpha,mu0,scenario)
        if st.button('Analyse Data', type='primary', use_container_width=True, key='mp_run'):
            st.session_state.pop('mp_result', None)
            pairs = data[[g1,g2]].replace([np.inf,-np.inf],np.nan).dropna()
            a,b = pairs.to_numpy(dtype=float).T
            n = len(a)
            if n < 2:
                st.error('At least two complete matched pairs are required.')
            else:
                try:
                    result = calculate(a,b,direction,alpha,mu0)
                    if not np.isfinite(result).all():
                        raise ValueError('The test results are outside the numerical range.')
                    st.session_state['mp_result'] = (signature,result,n)
                except ValueError as exc:
                    st.error(str(exc))

    saved = st.session_state.get('mp_result')
    if saved is None or saved[0] != signature:
        st.info('Select Analyse Data to generate or update the results.')
        return
    _, (m1,m2,s1,s2,md,sd,df,t,p,c), n = saved
    reject = p <= alpha
    conclusion = 'Reject H₀' if reject else 'Do not reject H₀'
    critical = (-c,c) if direction=='two-sided' else (c if direction=='greater' else -c,)
    crit = '± ' + f'{c:.5g}' if direction=='two-sided' else f'{critical[0]:.5g}'
    st.caption(f'{g1} − {g2} | Complete matched pairs: {n:,} | Excluded: {len(data)-n:,}')
    with st.container(key='mp_output_nav'):
        view = st.radio('Output options', ['Metrics','Tables','Visuals','Interpretation'],
                        horizontal=True, label_visibility='collapsed', key='mp_output_view')
    if view == 'Metrics':
        st.markdown(f'<h3 style="font-size: 17pt; color: maroon;">{title}</h3>', unsafe_allow_html=True)
        st.write(f'**Sample 1 (μ₁):** {g1}  |  **Sample 2 (μ₂):** {g2}')
        st.markdown('<strong>Mean difference: μ<sub>d</sub> = μ₁ − μ₂</strong>', unsafe_allow_html=True)
        st.markdown(hypothesis_text, unsafe_allow_html=True)
        st.markdown('<h4 style="font-size: 16pt;">Sample evidence</h4>', unsafe_allow_html=True)
        st.markdown(sample_table(g1,g2,m1,m2,s1,s2,md,sd,n), unsafe_allow_html=True)
        st.markdown('<h4 style="font-size: 16pt;">Statistical evidence</h4>', unsafe_allow_html=True)
        conclusion_color = '#f2a29a' if reject else '#dcefd8'
        st.markdown(table_html('Statistical evidence', [
            row(cell('Significance level (α)', True), cell('p-value', True)),
            row(cell(f'{alpha:.2%}'), cell(pformat(p))),
            row(cell('t-Critical', True), cell('t-statistic (t-stat)', True)),
            row(cell(crit), cell(f'{t:.5g}')),
            row(cell('Degrees of freedom', True), cell('Matched pairs (n)', True)),
            row(cell(f'{df:,}'), cell(f'{n:,}')),
            row(cell('Statistical conclusion', True, span=2)),
            row(cell(conclusion, span=2,
                     extra=f'background-color:{conclusion_color}; color:#222; font-weight:700;')),
        ], [50,50]), unsafe_allow_html=True)
    elif view == 'Tables':
        st.markdown('<h3 style="font-size: 20pt;">Descriptive statistics</h3>', unsafe_allow_html=True)
        st.markdown(sample_table(g1,g2,m1,m2,s1,s2,md,sd,n), unsafe_allow_html=True)
        st.caption(f'Sample 1 − Sample 2 mean difference: {md:.4f}')
    elif view == 'Visuals':
        st.markdown('<h3 style="font-size: 20pt;">Comparison of sample means</h3>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3.5), layout='constrained')
        bars = ax.bar([0,1], [m1,m2], color=['#5186ba','#e4a44e'], width=.55)
        ax.set_xticks([0,1], [f'Sample 1\n{g1}',f'Sample 2\n{g2}'])
        ax.set_ylabel('Sample mean')
        ax.axhline(0,color='gray',lw=.7)
        ax.bar_label(bars,fmt='%.3g',padding=3)
        ax.margins(y=.2)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close(fig)
        st.markdown('<h3 style="font-size: 20pt;">Rejection regions and p-value</h3>', unsafe_allow_html=True)
        r = dict(df=df, t=t, p=p, direction=direction, critical=critical)
        fig = graph(r); st.pyplot(fig); plt.close(fig)
        st.caption('Red = rejection; green = non-rejection; blue hatching = p-value area, including any overlap. Dashed red lines = critical t. Tails extend beyond the plotted range.')
        st.write('Critical t: '+', '.join(f'{k:.6g}' for k in critical))
        if abs(t) > min(max(5.,1.18*max(abs(k) for k in critical)),1e6)*.98:
            st.caption('The observed t is off scale; its marker indicates the direction only.')
    elif view == 'Interpretation':
        st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
        if scenario:
            st.markdown('**Scenario supplied by the user**')
            st.write(scenario)
        st.markdown('**Management question**')
        st.write(labels[direction])
        relation = {'less':'less than','greater':'greater than','two-sided':'different from'}[direction]
        if reject:
            st.info(f'Reject H₀. The sample provides statistically significant evidence that the population mean difference is {relation} {mu0:g} (p = {pformat(p)}).')
            action = 'Assess whether the size and direction of the observed difference meet the management objective. Consider costs, benefits and other possible explanations before implementing or extending any intervention.'
        else:
            st.info(f'Do not reject H₀. There is insufficient evidence that the population mean difference is {relation} {mu0:g} (p = {pformat(p)}). This does not prove that the benchmark is correct or that no change occurred.')
            action = 'Avoid making a firm decision based solely on this result. Review the variability of differences, sample size and data quality; consider collecting more matched observations if the decision is important.'
        st.write(f'The average for {g1} is {m1:.4g}, compared with {m2:.4g} for {g2}. Across {n} matched pairs, the average signed difference ({g1} minus {g2}) is {md:.4g}. The standard deviation of individual differences is {sd:.4g}, indicating how much the changes vary between pairs.')
        st.write(f'The test produced t = {t:.4f}, with {df} degrees of freedom and a p-value of {pformat(p)}, compared with the significance level of {alpha:.2%}.')
        st.markdown('**Course of action**')
        st.write(action)
        st.markdown('**Management Takeaway**')
        st.write('A matched pairs test evaluates the average within-pair difference. Statistical significance must be considered alongside practical importance; the test alone does not establish causation.')
        st.markdown('**Assumptions and cautions**')
        st.write('Measurements must be correctly paired, pairs independent of one another and representative of the population. For small samples, differences should be approximately normal without severe outliers. Incomplete pairs are excluded together.')
        if n<30:
            st.warning('Small sample: check the distribution of paired differences and outliers before relying on the test.')


if __name__ == '__main__':
    main()
