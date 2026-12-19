"""X-Static: Statistics for Managers – two independent proportions (pooled z-test).
Install: python -m pip install streamlit pandas numpy scipy matplotlib openpyxl
Run: python -m streamlit run App9-Prop2.py
Mobile LAN: append --server.address 0.0.0.0 and open the Network URL on your phone.
"""
import io
import hashlib
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from html import escape


def calculate(x1,n1,x2,n2,direction,alpha):
    if min(n1,n2)<=0: raise ValueError('Both samples need valid observations.')
    p1,p2=x1/n1,x2/n2
    pool=(x1+x2)/(n1+n2)
    se=np.sqrt(pool*(1-pool)*(1/n1+1/n2))
    if se==0: raise ValueError('All observations have the same outcome; the z-test is undefined.')
    z=(p1-p2)/se
    p={'less':stats.norm.cdf(z),'greater':stats.norm.sf(z),'two-sided':2*stats.norm.sf(abs(z))}[direction]
    c=stats.norm.isf(alpha/2 if direction=='two-sided' else alpha)
    return p1,p2,pool,z,p,c


def pformat(p):
    return '< 1e-300' if p == 0 else (f'{p:.3e}' if p < .0001 else f'{p:.6f}'.rstrip('0').rstrip('.'))

def graph(r):
    z, d, cs = r['z'], r['direction'], r['critical']
    # Keep the central distribution readable even for extreme statistics.
    limit = max(5., 1.18*max(abs(c) for c in cs))
    limit = min(limit, 1e6)
    shown = np.clip(z, -limit*.98, limit*.98)
    grid = np.unique(np.r_[np.linspace(-limit,limit,2401), cs,
                          np.clip([z,-abs(z),abs(z)],-limit,limit)])
    y = stats.norm.pdf(grid)
    if d == 'less':
        reject, parea = grid<=cs[0], grid<=z
        bounds = [z]
    elif d == 'greater':
        reject, parea = grid>=cs[0], grid>=z
        bounds = [z]
    else:
        reject, parea = (grid<=cs[0])|(grid>=cs[1]), abs(grid)>=abs(z)
        bounds = [-abs(z),abs(z)]
    fig, ax = plt.subplots(figsize=(6,4.7), layout='constrained')
    peak = stats.norm.pdf(0)
    ax.fill_between(grid,0,y,color='#dceee3')
    ax.fill_between(grid,0,y,where=reject,color='#f2a29a')
    ax.fill_between(grid,0,y,where=parea,facecolor='none',edgecolor='#245ca5',hatch='////',linewidth=0.0)
    ax.plot(grid,y,color='#20354b',lw=1.6)
    for c in cs:
        ax.axvline(c,color='#b43b36',ls='--',lw=1.2)
    ax.axvline(shown,color='#174f99',lw=1.7)
    ax.plot(shown,0,'v',color='#174f99',clip_on=False)
    suffix = ' (off scale)' if abs(z)>limit*.98 else ''
    ax.annotate(f'z-stat = {z:.4g}{suffix}',xy=(shown,0),xytext=(.5,-.16),
                textcoords='axes fraction',ha='center',color='#174f99',fontsize=10,
                arrowprops=dict(arrowstyle='->',color='#174f99'))
    # Label the non-rejection region using a point inside it.
    center = 0. if d=='two-sided' else (max(0.,cs[0]+.5) if d=='less' else min(0.,cs[0]-.5))
    ax.annotate('Non-rejection of H₀',xy=(center,stats.norm.pdf(center)*.65),
                xytext=(.5,.96),textcoords='axes fraction',ha='center',fontsize=10,
                arrowprops=dict(arrowstyle='->',color='#35724c'),color='#235d3a')
    for i,b in enumerate(bounds):
        side = -1 if (d=='less' or (d=='two-sided' and i==0)) else 1
        target = float(np.clip(b+side*.35,-limit*.98,limit*.98))
        ax.annotate(('p = '+pformat(r['p'])) if i==0 else 'Other p-value tail',
                    xy=(target,stats.norm.pdf(target)*.5),
                    xytext=(.04 if side<0 else .96,.67 if i==0 else .48),
                    textcoords='axes fraction',ha='left' if side<0 else 'right',
                    fontsize=9,color='#174f99',arrowprops=dict(arrowstyle='->',color='#174f99'))
    ax.set(xlim=(-limit,limit),ylim=(0,peak*1.28),ylabel='Density',title='Standard normal (z) distribution')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[Patch(facecolor='#dceee3',label='Non-rejection region'),
                       Patch(facecolor='#f2a29a',label='Rejection region'),
                       Patch(facecolor='white',edgecolor='#245ca5',hatch='////',label='p-value area')],
              loc='upper center',bbox_to_anchor=(.5,-.25),fontsize=9,ncol=1,frameon=False)
    return fig

def distribution(z,p,c,direction):
    critical = (-c,c) if direction=='two-sided' else (c if direction=='greater' else -c,)
    return graph(dict(z=z,p=p,direction=direction,critical=critical))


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


def sample_table(g1, g2, x1, x2, n1, n2, p1, p2):
    return table_html('Sample evidence', [
        row(*(cell(h, True) for h in ('Group', 'Frequency count', 'Sample size (n)', 'Sample proportion'))),
        row(cell(g1), cell(f'{x1:,}'), cell(f'{n1:,}'), cell(f'{p1:.2%}')),
        row(cell(g2), cell(f'{x2:,}'), cell(f'{n2:,}'), cell(f'{p2:.2%}')),
    ], [28, 24, 24, 24])


def main():
    import streamlit as st
    st.set_page_config(page_title='X-Static: Statistics for Managers', layout='centered')
    # Scope the fixed bottom navigation to this app's output selector only.
    st.markdown('''<style>
    .block-container {max-width: 760px; padding-top: 2rem; padding-bottom: 7rem;}
    .st-key-p2_output_nav div[data-testid="stRadio"] {position: fixed; bottom: 0; left: 0; right: 0; z-index: 999; background: var(--background-color, white); padding: 12px 16px max(18px, env(safe-area-inset-bottom)); border-top: 1px solid #aaa;}
    .st-key-p2_output_nav div[data-testid="stRadio"] [role="radiogroup"] {justify-content: space-around; gap: 4px; max-width: 760px; margin: auto; flex-wrap: nowrap;}
    @media (max-width: 480px) {
     .st-key-p2_output_nav div[data-testid="stRadio"] {padding-left: 4px; padding-right: 4px;}
     .st-key-p2_output_nav div[data-testid="stRadio"] [role="radiogroup"] label {margin: 0; gap: 3px;}
     .st-key-p2_output_nav div[data-testid="stRadio"] [role="radiogroup"] label p {font-size: 12px;}
    }
    </style>''', unsafe_allow_html=True)

    @st.cache_data
    def sheets(raw):
        with pd.ExcelFile(io.BytesIO(raw), engine='openpyxl') as book:
            return book.sheet_names

    @st.cache_data
    def read_sheet(raw, sheet):
        return pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine='openpyxl').replace([np.inf,-np.inf],np.nan)

    st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-size: 20pt; color: maroon;">Hypothesis Test:<br>Two Independent Proportions</h3>', unsafe_allow_html=True)
    st.caption('Two-sample z-test • Pooled proportion')
    upload = st.file_uploader('1. Select an Excel file', type=['xlsx','xlsm'], key='p2_file')
    if upload is None:
        st.session_state.pop('p2_result', None)
        st.info('Choose a workbook with column headings in the first row.')
        return
    raw = upload.getvalue()
    with st.expander('Input and test settings', expanded='p2_result' not in st.session_state):
        try:
            sheet = st.selectbox('2. Select worksheet', sheets(raw), key='p2_sheet')
            data = read_sheet(raw, sheet)
        except Exception as exc:
            st.error(f'Unable to read workbook: {exc}')
            return
        cols = [c for c in data.columns if data[c].notna().any()]
        if len(cols) < 2:
            st.warning('Two variables are required.')
            return
        outcome = st.selectbox('3a. Select categorical variable of interest', cols, index=None, key='p2_outcome')
        if outcome is None:
            return
        event = st.selectbox('3b. Select category of interest (success)', data[outcome].dropna().unique().tolist(),
                             index=None, key='p2_event_'+str(outcome))
        if event is None:
            return
        groups = [c for c in cols if c != outcome and data[c].nunique(dropna=True) >= 2]
        if not groups:
            st.warning('No grouping variable with at least two categories.')
            return
        group = st.selectbox('3c. Select categorical grouping variable', groups, index=None, key='p2_group')
        st.caption('Text categories or numeric category codes are accepted. Select genuine categorical variables, not continuous measurements.')
        if group is None:
            return
        cats = data[group].dropna().unique().tolist()
        st.caption(f'{len(cats)} categories identified')
        context = (hashlib.sha256(raw).hexdigest(), sheet, outcome, event, group)
        widget_context = hashlib.sha256(repr(context).encode()).hexdigest()
        g1 = st.selectbox('4a. Sample 1 (π₁) – select category', cats, index=None, key='p2_g1_'+widget_context)
        if g1 is None:
            return
        remaining = [g for g in cats if g != g1]
        if len(remaining) == 1:
            g2 = remaining[0]
            st.write(f'**4b. Sample 2 (π₂):** {g2} (automatically assigned)')
        else:
            g2 = st.selectbox('4b. Sample 2 (π₂) – select category', remaining, index=None, key='p2_g2_'+widget_context+repr(g1))
            if g2 is None:
                return
            st.info('All other categories will be excluded from this analysis.')
        scenario = st.text_area('Scenario', max_chars=300, height=100,
                                placeholder='e.g. Compare the proportion of customers buying Brand A in two groups.',
                                help='Optional: describe the business context, units or purpose (maximum 300 characters).',
                                key='p2_scenario').strip()
        labels = {d: f'Is the proportion with {outcome} = {event} for {g1} {r} that for {g2}?'
                  for d,r in [('less','lower than'),('two-sided','different from'),('greater','higher than')]}
        direction = st.selectbox('5. Select the test direction (management question)', list(labels),
                                 format_func=lambda d: labels[d], index=None,
                                 key='p2_direction_'+widget_context+repr((g1,g2)))
        if direction is None:
            return
        h0, h1 = {'less': ('≥','<'), 'greater': ('≤','>'), 'two-sided': ('=','≠')}[direction]
        title = {'less':'Lower-tailed test – Two Proportions',
                 'greater':'Upper-tailed test – Two Proportions',
                 'two-sided':'Two-tailed test – Two Proportions'}[direction]
        hypothesis_text = f'**H₀: π₁ {h0} π₂**  \n**H₁: π₁ {h1} π₂**'
        st.markdown(f'<p style="font-size: 14pt; color: maroon;">{title}</p>', unsafe_allow_html=True)
        st.write(f'**Sample 1 (π₁):** {g1}  |  **Sample 2 (π₂):** {g2}')
        st.write(f'**Category of interest:** {outcome} = {event}')
        st.markdown(hypothesis_text)
        alpha = st.number_input('6. Level of significance (%)', min_value=.1, max_value=25.,
                                value=5., step=.5, format='%.2f', key='p2_alpha')/100
        signature = (context, repr(g1), repr(g2), direction, alpha, scenario)

        if st.button('Analyse Data', type='primary', use_container_width=True, key='p2_run'):
            st.session_state.pop('p2_result', None)
            a = data.loc[data[group]==g1, outcome].dropna()
            b = data.loc[data[group]==g2, outcome].dropna()
            n1,n2 = len(a),len(b)
            x1,x2 = int((a==event).sum()),int((b==event).sum())
            try:
                result = calculate(x1,n1,x2,n2,direction,alpha)
                st.session_state['p2_result'] = (signature,result,x1,x2,n1,n2)
            except ValueError as exc:
                st.error(str(exc))

    saved = st.session_state.get('p2_result')
    if saved is None or saved[0] != signature:
        st.info('Select Analyse Data to generate or update the results.')
        return
    _, (p1,p2,pool,z,p,c), x1,x2,n1,n2 = saved
    adequate = min(n1*pool,n2*pool,n1*(1-pool),n2*(1-pool)) >= 5
    if not adequate:
        st.warning('At least one expected success or failure count is below 5. The normal approximation may be unreliable; consider an exact test. Results below are provisional.')
    reject = p <= alpha
    conclusion = ('Reject H₀' if reject else 'Do not reject H₀') + (' — provisional' if not adequate else '')
    critical = (-c,c) if direction=='two-sided' else (c if direction=='greater' else -c,)
    crit = '± ' + f'{c:.5g}' if direction=='two-sided' else f'{critical[0]:.5g}'
    st.caption(f'{outcome} by {group} | Category: {event} | Valid observations: {n1+n2:,} | Excluded: {len(data)-n1-n2:,}')
    with st.container(key='p2_output_nav'):
        view = st.radio('Output options', ['Metrics','Tables','Visuals','Interpretation'],
                        horizontal=True, label_visibility='collapsed', key='p2_output_view')
    if view == 'Metrics':
        st.markdown(f'<h3 style="font-size: 17pt; color: maroon;">{title}</h3>', unsafe_allow_html=True)
        st.write(f'**Sample 1 (π₁):** {g1}  |  **Sample 2 (π₂):** {g2}')
        st.write(f'**Category of interest:** {outcome} = {event}')
        st.markdown(hypothesis_text)
        st.markdown('<h4 style="font-size: 16pt;">Sample evidence</h4>', unsafe_allow_html=True)
        st.markdown(sample_table(g1,g2,x1,x2,n1,n2,p1,p2), unsafe_allow_html=True)
        st.markdown('<h4 style="font-size: 16pt;">Statistical evidence</h4>', unsafe_allow_html=True)
        conclusion_color = '#f2a29a' if reject else '#dcefd8'
        st.markdown(table_html('Statistical evidence', [
            row(cell('Significance level (α)', True), cell('p-value', True)),
            row(cell(f'{alpha:.2%}'), cell(pformat(p))),
            row(cell('z-Critical', True), cell('z-statistic (z-stat)', True)),
            row(cell(crit), cell(f'{z:.5g}')),
            row(cell('Statistical conclusion', True, span=2)),
            row(cell(conclusion, span=2,
                     extra=f'background-color:{conclusion_color}; color:#222; font-weight:700;')),
        ], [50,50]), unsafe_allow_html=True)
    elif view == 'Tables':
        st.markdown('<h3 style="font-size: 20pt;">Sample evidence</h3>', unsafe_allow_html=True)
        st.markdown(sample_table(g1,g2,x1,x2,n1,n2,p1,p2), unsafe_allow_html=True)
        st.caption(f'Category of interest: {event} | Sample 1 − Sample 2: {(p1-p2)*100:+.2f} percentage points | Pooled proportion: {pool:.2%}')
        st.caption(f'Missing outcomes excluded: {int((data[group]==g1).sum())-n1} and {int((data[group]==g2).sum())-n2}, respectively.')
    elif view == 'Visuals':
        st.markdown('<h3 style="font-size: 20pt;">Comparison of sample proportions</h3>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3.5), layout='constrained')
        bars = ax.bar([0,1], [p1,p2], color=['#5186ba','#e4a44e'], width=.55)
        ax.set_xticks([0,1], [f'Sample 1\n{g1}',f'Sample 2\n{g2}'])
        ax.set_ylabel('Sample proportion')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0,1.12)
        ax.set_yticks(np.linspace(0,1,5))
        ax.bar_label(bars, labels=[f'{p1:.2%}',f'{p2:.2%}'], padding=3)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close(fig)
        st.markdown('<h3 style="font-size: 20pt;">Rejection regions and p-value</h3>', unsafe_allow_html=True)
        r = dict(z=z,p=p,direction=direction,critical=critical)
        fig = graph(r); st.pyplot(fig); plt.close(fig)
        st.caption('Red = rejection; green = non-rejection; blue hatching = p-value area, including any overlap. Dashed red lines = critical z. Tails extend beyond the plotted range.')
        st.write('Critical z: '+', '.join(f'{k:.6g}' for k in critical))
        if abs(z) > min(max(5.,1.18*max(abs(k) for k in critical)),1e6)*.98:
            st.caption('The observed z is off scale; its marker indicates the direction only.')
    elif view == 'Interpretation':
        st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
        if scenario:
            st.markdown('**Scenario supplied by the user**')
            st.write(scenario)
        st.markdown('**Management question**')
        st.write(labels[direction])
        st.write(f'For {outcome} = {event}, {x1} of {n1} observations ({p1:.2%}) in {g1} and {x2} of {n2} ({p2:.2%}) in {g2} have the selected outcome. The signed difference is {(p1-p2)*100:+.2f} percentage points (Sample 1 minus Sample 2).')
        relation = {'less':'lower than','greater':'higher than','two-sided':'different from'}[direction]
        if not adequate:
            st.info('The normal approximation is unreliable for these counts. Confirm with an exact test before drawing a population conclusion.')
        elif reject:
            st.info(f'At the {alpha:.2%} significance level, there is sufficient evidence that the population proportion for {g1} is {relation} that for {g2} (p = {pformat(p)}).')
        else:
            st.info(f'At the {alpha:.2%} significance level, there is insufficient evidence that the population proportion for {g1} is {relation} that for {g2} (p = {pformat(p)}). This does not establish equality.')
        takeaway = ('Confirm the finding with an appropriate exact test before making decisions.' if not adequate else
                    'Investigate the reasons for the difference and assess whether its magnitude justifies different management actions for the two groups.' if reject else
                    'Avoid changing policy solely on this evidence; consider collecting more representative data if the difference could be commercially important.')
        st.markdown('**Management Takeaway**')
        st.write(takeaway+' Statistical significance does not establish causation or commercial value.')
        st.markdown('**Assumptions and cautions**')
        st.write('Independent, representative observations; one outcome per observation; mutually exclusive groups; adequate expected success and failure counts (at least 5 each under the null). Missing outcomes are excluded, and all other valid outcome categories count as non-events. Not suitable for paired data.')


if __name__ == '__main__':
    main()
