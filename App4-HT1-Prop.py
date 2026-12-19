"""Statistics for Managers: one-sample z-test.
Install: python -m pip install streamlit pandas numpy openpyxl matplotlib scipy
Run: python -m streamlit run "App4-HT1-Prop.py"
Mobile LAN: append --server.address 0.0.0.0 and open the Network URL on your phone.
"""
import io
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

CLAIMS = {
    'Less than (<)': ('less', '≥', '<'),
    'Equal to (=)': ('two-sided', '=', '≠'),
    'Greater than (>)': ('greater', '≤', '>'),
    'Less than or equal to (≤)': ('greater', '≤', '>'),
    'Greater than or equal to (≥)': ('less', '≥', '<'),
}
TITLES = {'less':'Lower-tailed test – Single Proportion',
          'greater':'Upper-tailed test – Single Proportion',
          'two-sided':'Two-tailed test – Single Proportion'}

def analyse(x, pi0, alpha, direction):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2 or not np.isin(x, [0, 1]).all():
        raise ValueError('At least two valid binary observations are required.')
    if not 0 < pi0 < 1 or not 0 < alpha < 1:
        raise ValueError('Benchmark proportion and significance must be strictly between 0 and 100%.')
    if min(n*pi0, n*(1-pi0)) < 5:
        raise ValueError('Normal approximation unsuitable: both expected counts under H₀ must be at least 5. Use an exact binomial test instead.')
    count = int(x.sum())
    prop = count/n
    se = np.sqrt(pi0*(1-pi0)/n)
    z = (prop-pi0)/se
    if direction == 'less':
        p, critical = stats.norm.cdf(z), (stats.norm.ppf(alpha),)
    elif direction == 'greater':
        p, critical = stats.norm.sf(z), (stats.norm.isf(alpha),)
    elif direction == 'two-sided':
        c = stats.norm.isf(alpha/2)
        p, critical = 2*stats.norm.sf(abs(z)), (-c,c)
    else:
        raise ValueError('Unknown test direction.')
    return dict(n=n, count=count, prop=prop, se=se, z=z, p=float(p),
                critical=critical, reject=p<=alpha, direction=direction, alpha=alpha, pi0=pi0)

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

def interpretation(r):
    phrase={'less':'below','greater':'above','two-sided':'different from'}[r['direction']]
    benchmark=f"{r['pi0']:.2%}"
    if r['reject']:
        return f'The sample provides sufficient evidence that the true population proportion is {phrase} the benchmark of {benchmark}.'
    return f'The sample does not provide sufficient evidence that the true population proportion is {phrase} the benchmark of {benchmark}.'

def main():
    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        raise SystemExit('Launch with: python -m streamlit run "App5-HT1(Prop).py"')
    st.set_page_config(page_title='Statistics for Managers',layout='centered')
    st.markdown('''<style>
    .block-container {max-width:760px;padding-top:2rem;padding-bottom:7rem;}
    div[data-testid="stRadio"] {position:fixed;bottom:0;left:0;right:0;z-index:999;background:var(--background-color,white);padding:12px 8px max(18px,env(safe-area-inset-bottom));border-top:1px solid #aaa;}
    div[data-testid="stRadio"] [role="radiogroup"] {justify-content:space-around;max-width:760px;margin:auto;flex-wrap:nowrap;gap:4px;}
    [data-testid="stMetricValue"] {font-size:clamp(1rem,4vw,1.6rem);}
    </style>''',unsafe_allow_html=True)
    @st.cache_data
    def sheets(raw):
        with pd.ExcelFile(io.BytesIO(raw),engine='openpyxl') as book:
            return book.sheet_names
    @st.cache_data
    def read_sheet(raw,sheet):
        return pd.read_excel(io.BytesIO(raw),sheet_name=sheet,engine='openpyxl',keep_default_na=False)

    st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    # st.title('Statistics for Managers')
    st.markdown('<h3 style="font-size: 20pt; color: maroon;">Hypothesis Test:<br>Single Population Proportion</h3>', unsafe_allow_html=True)
    # st.subheader('Hypothesis Test: Single Population Proportion')
    st.caption('One-sample z-test • Standard normal approximation')
    upload=st.file_uploader('1. Select an Excel file',type=['xlsx','xlsm'])
    if upload is None:
        st.session_state.pop('ht_result',None)
        st.info('Choose a workbook with column headings in the first row.')
        st.stop()
    raw=upload.getvalue()
    with st.expander('Input and test settings',expanded='ht_result' not in st.session_state):
        try:
            sheet=st.selectbox('2. Select worksheet',sheets(raw))
            data=read_sheet(raw,sheet)
        except Exception as exc:
            st.error(f'Unable to read workbook: {exc}'); st.stop()
        cols=data.columns.tolist()
        if not cols:
            st.warning('No columns found.'); st.stop()
        variable=st.selectbox('3. Select categorical variable',cols)
        values=data[variable].dropna().astype(str)
        values=values[values.str.strip().ne('')]
        if values.empty:
            st.warning('No valid categorical observations.'); st.stop()
        categories=sorted(values.unique(),key=lambda v:(v.casefold(),v))
        success=st.selectbox('3a. Select category of interest (success)',categories)
        x=values.eq(success).astype(int)
        pi0=st.number_input('4. Hypothesised population proportion (π₀) (%)',
                            min_value=.01,max_value=99.99,value=50.0,step=.5,format='%.2f')/100
        claim=st.selectbox('5. Claim about the population proportion',list(CLAIMS),index=1)
        direction,h0,h1=CLAIMS[claim]

        st.markdown(f'<p style="font-size: 14pt; color: maroon;">{TITLES[direction]}</p>', unsafe_allow_html=True)
        # st.caption(TITLES[direction])
        st.markdown(f'**H₀: π {h0} {pi0:.2%}**  \n**H₁: π {h1} {pi0:.2%}**')
        alpha=st.number_input('6. Level of significance (%)',min_value=.01,max_value=99.99,value=5.0,step=.5,format='%.2f')/100
        key=(hashlib.sha256(raw).hexdigest(),sheet,variable,success,pi0,claim,alpha)
        run=st.button('Analyse Data',type='primary',use_container_width=True)
        if run:
            st.session_state.pop('ht_result',None)
            try:
                result=analyse(x,pi0,alpha,direction)
                st.session_state['ht_result']=(key,result)
            except ValueError as exc:
                st.error(str(exc))
    saved=st.session_state.get('ht_result')
    if saved is None or saved[0]!=key:
        st.info('Select Analyse Data to generate or update the results.'); st.stop()
    r=saved[1]
    st.caption(f'{variable} | Category: {success} | Valid observations: {r["n"]:,} | Excluded: {len(data)-r["n"]:,}')
    view=st.radio('Output options',['Metrics','Visuals','Interpretation'],horizontal=True,label_visibility='collapsed')
    if view=='Metrics':
        st.markdown(f'<h3 style="font-size: 17pt; color: maroon;">{TITLES[direction]}</h3>', unsafe_allow_html=True)
        # st.subheader(TITLES[direction])
        st.markdown(f'**H₀: π {h0} {pi0:.2%}**  \n**H₁: π {h1} {pi0:.2%}**')
        
        from html import escape

        # Match the bordered Metrics tables in App1-DS-Num.py.
        cell_style = ('border:1px solid #b8b8b8; padding:7px 4px; '
                      'text-align:center; vertical-align:middle; overflow-wrap:anywhere;')

        def cell(value, heading=False, span=1, extra=''):
            tag = 'th' if heading else 'td'
            weight = '700' if heading else '400'
            return (f'<{tag} colspan="{span}" style="{cell_style} font-weight:{weight}; {extra}">'
                    f'{escape(str(value))}</{tag}>')

        def row(*cells):
            return '<tr>' + ''.join(cells) + '</tr>'

        def evidence_table(label, rows):
            html = ('<div style="width:100%; overflow-x:auto;">'
                    f'<table aria-label="{escape(label)}" style="border-collapse:collapse; '
                    'table-layout:fixed; width:100%; font-size:14px; margin-bottom:8px;">'
                    '<colgroup><col style="width:50%;"><col style="width:50%;"></colgroup><tbody>'
                    + ''.join(rows) + '</tbody></table></div>')
            st.markdown(html, unsafe_allow_html=True)

        st.markdown('<h4 style="font-size: 16pt;">Sample evidence</h4>', unsafe_allow_html=True)
        evidence_table('Sample evidence', [
            row(cell('Sample proportion (p)', True), cell('Success count (x)', True)),
            row(cell(f'{r["prop"]:.2%}'), cell(f'{r["count"]:,}')),
            row(cell('Sample size (n)', True), cell('')),
            row(cell(f'{r["n"]:,}'), cell('')),
        ])

        st.markdown('<h4 style="font-size: 16pt;">Statistical evidence</h4>', unsafe_allow_html=True)
        critical = ('± ' + f'{r["critical"][-1]:.5g}' if len(r['critical']) == 2
                    else f'{r["critical"][0]:.5g}')
        conclusion = 'Reject H₀' if r['reject'] else 'Do not reject H₀'
        conclusion_color = '#f2a29a' if r['reject'] else '#dcefd8'
        evidence_table('Statistical evidence', [
            row(cell('Significance level (α)', True), cell('p-value', True)),
            row(cell(f'{alpha:.2%}'), cell(pformat(r['p']))),
            row(cell('z-Critical', True), cell('z-statistic (z-stat)', True)),
            row(cell(critical), cell(f'{r["z"]:.5g}')),
            row(cell('Statistical conclusion', True, span=2)),
            row(cell(conclusion, span=2,
                     extra=f'background-color:{conclusion_color}; color:#222; font-weight:700;')),
        ])
        with st.expander('Supporting sample statistics and assumptions'):
            st.write(f'Successes: {r["count"]:,} | Other observations: {r["n"]-r["count"]:,}')
            st.write(f'Standard error under H₀: {r["se"]:.8g}')
            st.write(f'Expected successes: {r["n"]*pi0:.2f} | Expected failures: {r["n"]*(1-pi0):.2f}')
            st.caption('Requires independent, representative observations, a binary success/non-success outcome, and expected successes and failures under H₀ of at least 5 each. Missing and blank observations are excluded.')
    elif view=='Visuals':
        st.subheader('Rejection regions and p-value')
        fig=graph(r); st.pyplot(fig); plt.close(fig)
        st.caption('Red = rejection; green = non-rejection; blue hatching = p-value area, including any overlap. Dashed red lines = critical z. Tails extend beyond the plotted range.')
        st.write('Critical z: '+', '.join(f'{c:.6g}' for c in r['critical']))
        if abs(r['z'])>max(5.,1.18*max(abs(c) for c in r['critical']))*.98:
            st.caption('The observed z is off scale; its marker indicates the direction only.')
    else:
        st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
        # st.subheader('Management interpretation')
        st.write(f'Category of interest: {success}')
        st.info(interpretation(r))

if __name__=='__main__':
    main()
