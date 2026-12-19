"""Statistics for Managers — One Factor ANOVA.
Install: python -m pip install streamlit pandas numpy openpyxl matplotlib scipy
Run: python -m streamlit run App5-An1.py --server.address 0.0.0.0
"""
import io
import hashlib
import html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats


def pformat(p):
    return '< 1e-300' if p == 0 else f'{p:.3e}' if p < .0001 else f'{p:.6f}'.rstrip('0').rstrip('.')


def analyse(data, response, group, alpha):
    if response == group or not 0 < alpha < 1:
        raise ValueError('Select distinct variables and a valid significance level.')
    y = pd.to_numeric(data[response], errors='coerce').replace([np.inf,-np.inf],np.nan)
    g = data[group]
    valid = y.notna() & g.notna() & g.astype(str).str.strip().ne('')
    clean = pd.DataFrame({'y':y[valid], 'g':g[valid]})
    pairs = list(clean.groupby('g',sort=False,observed=True))
    names = [str(name) for name,_ in pairs]
    samples = [part.y.to_numpy(dtype=float) for _,part in pairs]
    k = len(samples)
    if k < 2: raise ValueError('At least two groups with valid observations are required.')
    if any(len(x)<2 for x in samples):
        raise ValueError('Each group must contain at least two valid observations.')
    n = np.array([len(x) for x in samples]); N = int(n.sum())
    means = np.array([x.mean() for x in samples]); s = np.array([x.std(ddof=1) for x in samples])
    grand = np.average(means,weights=n)
    ssb = float(np.sum(n*(means-grand)**2)); ssw = float(sum(np.sum((x-m)**2) for x,m in zip(samples,means)))
    d1,d2 = k-1,N-k
    msb,msw = ssb/d1,ssw/d2
    if not np.isfinite([ssb,ssw,msb,msw]).all() or msw<=0:
        raise ValueError('ANOVA requires positive finite pooled within-group variability.')
    f = msb/msw
    if not np.isfinite(f): raise ValueError('F-statistic is outside the numerical range.')
    p = float(stats.f.sf(f,d1,d2)); critical = float(stats.f.isf(alpha,d1,d2))
    return dict(names=names,samples=samples,k=k,n=n,N=N,means=means,s=s,ssb=ssb,ssw=ssw,d1=d1,d2=d2,msb=msb,msw=msw,f=f,p=p,critical=critical,alpha=alpha,reject=p<=alpha,excluded=len(data)-N)


def hypotheses(r):
    sub = str.maketrans('0123456789','₀₁₂₃₄₅₆₇₈₉')
    return 'H₀: '+' = '.join('μ'+str(i).translate(sub) for i in range(1,r['k']+1)), f"H₁: At least one μᵢ is different (i = 1, 2, …, {r['k']})"


def f_graph(r):
    f,c,d1,d2 = r['f'],r['critical'],r['d1'],r['d2']
    limit=max(4.,c*1.45,min(float(stats.f.ppf(.99,d1,d2)),c*3))
    # Use a broken-off-scale marker rather than flattening the central curve.
    shown=min(f,limit*.98)
    eps=limit/10000
    grid=np.unique(np.r_[np.linspace(eps,limit,3000),c,np.clip(f,eps,limit)])
    y=stats.f.pdf(grid,d1,d2)
    peak=float(np.max(y[grid>=limit*.015]))
    fig,ax=plt.subplots(figsize=(6,4.8),layout='constrained')
    ax.fill_between(grid,0,y,color='#dceee3')
    ax.fill_between(grid,0,y,where=grid>=c,color='#f2a29a')
    ax.fill_between(grid,0,y,where=grid>=f,facecolor='none',edgecolor='#245ca5',hatch='////',linewidth=0)
    ax.plot(grid,y,color='#20354b',lw=1.6)
    ax.axvline(c,color='#b43b36',ls='--',lw=1.2)
    ax.axvline(shown,color='#174f99',lw=1.5)
    ax.plot(shown,0,'v',color='#174f99',clip_on=False)
    ax.annotate(f'F-stat = {f:.4g}'+(' (off scale)' if f>limit*.98 else ''),xy=(shown,0),xytext=(.48,-.16),textcoords='axes fraction',ha='center',color='#174f99',fontsize=10,arrowprops=dict(arrowstyle='->',color='#174f99'))
    target=min(max(f+limit*.035,eps),limit*.99)
    ax.annotate('p = '+pformat(r['p'])+(' (tail off scale)' if f>=limit else ''),xy=(target,0 if f>=limit else min(peak,stats.f.pdf(target,d1,d2)*.55)),xytext=(.97,.68),textcoords='axes fraction',ha='right',color='#174f99',fontsize=9,arrowprops=dict(arrowstyle='->',color='#174f99'))
    ax.annotate(f'Critical F = {c:.4g}',xy=(c,min(peak,stats.f.pdf(c,d1,d2))),xytext=(.97,.91),textcoords='axes fraction',ha='right',color='#b43b36',fontsize=9,arrowprops=dict(arrowstyle='->',color='#b43b36'))
    ax.set(xlim=(0,limit),ylim=(0,peak*1.35),ylabel='Density',xlabel='',title=f'F-distribution (df = {d1}, {d2})')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[Patch(facecolor='#dceee3',label='Non-rejection region'),Patch(facecolor='#f2a29a',label='Rejection region'),Patch(facecolor='white',edgecolor='#245ca5',hatch='////',label='p-value area')],loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=9,ncol=1,frameon=False)
    return fig


def box_graph(r,response):
    fig,ax=plt.subplots(figsize=(6,max(3,1.5+.65*r['k'])),layout='constrained')
    pos=np.arange(1,r['k']+1)
    bp=ax.boxplot(r['samples'],vert=False,positions=pos,patch_artist=True,widths=.45,showfliers=True,medianprops={'color':'#26364a','linewidth':1.5})
    colors=plt.get_cmap('tab20')
    for i,b in enumerate(bp['boxes']): b.set_facecolor(colors(i%20)); b.set_alpha(.65)
    half=stats.t.ppf(.975,r['n']-1)*r['s']/np.sqrt(r['n'])
    ax.errorbar(r['means'],pos+.27,xerr=half,fmt='D',markersize=4,color='#20354b',capsize=4,label='Mean and 95% CI')
    ax.set_yticks(pos,labels=[f'{i+1}. {name}' for i,name in enumerate(r['names'])]); ax.invert_yaxis()
    ax.set_xlabel(str(response)); ax.set_title('Group box plots and 95% mean confidence intervals',fontsize=11)
    ax.grid(axis='x',alpha=.2); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=9)
    return fig


def interpretation(r,response,group):
    if not r['reject']:
        return f'At the {r["alpha"]:.2%} significance level, there is insufficient statistical evidence that the population mean of {response} differs across {group} groups. This does not establish that the means are equal. Management should consider practical differences, sample sizes and uncertainty before making decisions.'
    lo=int(np.argmin(r['means'])); hi=int(np.argmax(r['means']))
    return (f'At the {r["alpha"]:.2%} significance level, there is sufficient statistical evidence that not all population means of {response} are equal across {group} groups. '
            f'The largest observed sample mean is {r["names"][hi]} ({r["means"][hi]:.6g}) and the smallest is {r["names"][lo]} ({r["means"][lo]:.6g}), a difference of {r["means"][hi]-r["means"][lo]:.6g}. These groups are candidates for further investigation, not confirmed significantly different pairs. '
            'Use a Tukey HSD post-hoc comparison to identify significant pairs while controlling multiple comparisons. Management should assess the practical size and business implications of the differences.')


def anova_html(r):
    rows=[['Between',r['ssb'],r['d1'],r['msb'],r['f'],pformat(r['p'])],['Within',r['ssw'],r['d2'],r['msw'],'—','—'],['Total',r['ssb']+r['ssw'],r['N']-1,'—','—','—']]
    def cell(v): return html.escape(f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v))
    return '<div style="overflow-x:auto"><table class="anova"><thead><tr>'+''.join('<th>'+x+'</th>' for x in ['Variation','SS','df','MS','F-stat','p-value'])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main():
    import streamlit as st
    st.set_page_config(page_title='X-Static: Statistics for Managers',layout='centered')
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
    table.anova {border-collapse:collapse; table-layout:fixed; width:100%; font-size:14px; margin-bottom:8px;}
    table.anova th, table.anova td {border:1px solid #b8b8b8; padding:7px 4px; text-align:center; vertical-align:middle; overflow-wrap:anywhere;}
    table.anova th {font-weight:700;}
    table.anova td {font-weight:400;}

    table.anova:not(.sample-table) {
    min-width:0;
    width:100%;
    font-size:12px;
    }
    table.anova:not(.sample-table) th,
    table.anova:not(.sample-table) td {
        padding:5px 2px;
    }
    table.anova:not(.sample-table) th:nth-child(1) {width:23%;}
    table.anova:not(.sample-table) th:nth-child(2) {width:18%;}
    table.anova:not(.sample-table) th:nth-child(3) {width:9%;}
    table.anova:not(.sample-table) th:nth-child(4) {width:18%;}
    table.anova:not(.sample-table) th:nth-child(5) {width:15%;}
    table.anova:not(.sample-table) th:nth-child(6) {width:17%;}
    </style>''',unsafe_allow_html=True)
    @st.cache_data
    def sheets(raw):
        with pd.ExcelFile(io.BytesIO(raw),engine='openpyxl') as book: return book.sheet_names
    @st.cache_data
    def read_sheet(raw,sheet): return pd.read_excel(io.BytesIO(raw),sheet_name=sheet,engine='openpyxl')
    st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-size: 20pt; color: maroon;">Hypothesis Test:<br>One Factor ANOVA</h3>', unsafe_allow_html=True)
    st.caption('Comparison of independent population means')
    upload=st.file_uploader('1. Select an Excel file',type=['xlsx','xlsm'])
    if upload is None:
        st.session_state.pop('an_result',None); st.info('Choose a workbook with column headings in the first row.'); st.stop()
    raw=upload.getvalue()
    with st.expander('Input and test settings',expanded='an_result' not in st.session_state):
        try:
            sheet=st.selectbox('2. Select worksheet',sheets(raw)); data=read_sheet(raw,sheet)
        except Exception as exc: st.error(f'Unable to read workbook: {exc}'); st.stop()
        numeric=data.select_dtypes(include='number').columns.tolist()
        if not numeric or len(data.columns)<2: st.warning('A numeric response and a separate grouping column are required.'); st.stop()
        response=st.selectbox('3a. Select numeric response (Y)',numeric)
        groups=[c for c in data.columns if c!=response]; groups.sort(key=lambda c:c in numeric)
        group=st.selectbox('3b. Select categorical grouping variable',groups)
        st.caption('Text categories or numeric category codes are accepted. Select a genuine grouping variable, not a continuous measurement.')
        st.caption(f'Groups in source column: {data[group].nunique(dropna=True)}')
        alpha=st.number_input('4. Level of significance (%)',min_value=.01,max_value=99.99,value=5.,step=.5,format='%.2f')/100
        key=(hashlib.sha256(raw).hexdigest(),sheet,response,group,alpha)
        if st.button('Analyse Data',type='primary',use_container_width=True):
            st.session_state.pop('an_result',None)
            try: st.session_state['an_result']=(key,analyse(data,response,group,alpha))
            except ValueError as exc: st.error(str(exc))
    saved=st.session_state.get('an_result')
    if saved is None or saved[0]!=key: st.info('Select Analyse Data to generate or update the results.'); st.stop()
    r=saved[1]
    st.caption(f'{response} by {group} | Groups: {r["k"]} | Valid observations: {r["N"]:,} | Excluded: {r["excluded"]:,}')
    view=st.radio('Output options',['Metrics','Anova Table','Visuals','Interpretation'],horizontal=True,label_visibility='collapsed')
    if view=='Metrics':
        st.markdown('<h3 style="font-size: 17pt; color: maroon;">One Factor ANOVA</h3>', unsafe_allow_html=True)
        h0,h1=hypotheses(r)
        st.markdown(f'**{h0}**  \n**{h1}**')
        st.markdown('<h4 style="font-size: 16pt;">Sample evidence</h4>', unsafe_allow_html=True)
        headers = ['Group', 'Mean', 'Std dev', 'Size (n)']
        rows = []
        for name, m, s, n in zip(r['names'], r['means'], r['s'], r['n']):
            rows.append([html.escape(str(name)), f'{m:.8g}', f'{s:.8g}', f'{n:,}'])
        sample_table = ('<div style="overflow-x:auto"><table class="anova sample-table" aria-label="Sample evidence"><thead><tr>'
                        + ''.join('<th>'+h+'</th>' for h in headers)
                        + '</tr></thead><tbody>'
                        + ''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in rows)
                        + '</tbody></table></div>')
        st.markdown(sample_table, unsafe_allow_html=True)
        st.markdown('<h4 style="font-size: 16pt;">Statistical evidence</h4>', unsafe_allow_html=True)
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

        conclusion = 'Reject H₀' if r['reject'] else 'Do not reject H₀'
        conclusion_color = '#f2a29a' if r['reject'] else '#dcefd8'
        evidence_table('Statistical evidence', [
            row(cell('Significance level (α)', True), cell('p-value', True)),
            row(cell(f'{alpha:.2%}'), cell(pformat(r['p']))),
            row(cell('F-Critical', True), cell('F-statistic (F-stat)', True)),
            row(cell(f'{r["critical"]:.5g}'), cell(f'{r["f"]:.5g}')),
            row(cell('df (numerator)', True), cell('df (denominator)', True)),
            row(cell(f'{r["d1"]:,}'), cell(f'{r["d2"]:,}')),
            row(cell('Statistical conclusion', True, span=2)),
            row(cell(conclusion, span=2,
                     extra=f'background-color:{conclusion_color}; color:#222; font-weight:700;')),
        ])
    elif view=='Anova Table':
        st.markdown('<h3 style="font-size: 20pt;">Anova Table</h3>', unsafe_allow_html=True); st.markdown(anova_html(r),unsafe_allow_html=True)
        st.caption('SS = sum of squares; df = degrees of freedom; MS = mean square.')
    elif view=='Visuals':
        st.markdown('<h3 style="font-size: 20pt;">Multiple box plots</h3>', unsafe_allow_html=True); fig=box_graph(r,response); st.pyplot(fig); plt.close(fig)
        st.caption('Boxes show Q1–Q3, median and 1.5 IQR whiskers; points beyond whiskers are potential outliers. Diamonds and separate capped lines show sample means and individual 95% t confidence intervals, not simultaneous intervals.')
        st.markdown('<h3 style="font-size: 20pt;">Rejection region and p-value</h3>', unsafe_allow_html=True); fig=f_graph(r); st.pyplot(fig); plt.close(fig)
        st.caption('Red = rejection; green = non-rejection; blue hatching = p-value area, including overlap. The right tail extends beyond the plotted range. For df₁ = 1 the density rises without bound near zero and is clipped vertically for readability.')
        if r['f']>max(4.,r['critical']*1.45,min(float(stats.f.ppf(.99,r['d1'],r['d2'])),r['critical']*3))*.98: st.caption('Observed F is off scale; its marker indicates direction only.')
    else:
        st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True); st.info(interpretation(r,response,group))
        st.markdown('**Assumptions and cautions**')
        st.write('Independent, representative observations; approximately normal within-group errors; equal population variances. Check outliers and group variability. No outliers are automatically removed. Missing group or response values are excluded. Consider Welch ANOVA if equal variances are not plausible. Association does not establish causation.')

if __name__=='__main__': main()
