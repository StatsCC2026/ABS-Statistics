"""Statistics for Managers — Chi-square Test of Independence.
Install: python -m pip install streamlit pandas numpy openpyxl matplotlib scipy
Run: python -m streamlit run App6-Chi1.py --server.address 0.0.0.0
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


def analyse(data, row, col, alpha):
    if row == col or not 0 < alpha < 1:
        raise ValueError('Select two distinct variables and a valid significance level.')
    a,b = data[row],data[col]
    valid = a.notna() & b.notna() & a.astype(str).str.strip().ne('') & b.astype(str).str.strip().ne('')
    # Factorize original values to preserve numeric codes and text categories.
    ai, an = pd.factorize(a[valid], sort=False)
    bi, bn = pd.factorize(b[valid], sort=False)
    if len(an)<2 or len(bn)<2:
        raise ValueError('Each variable must have at least two observed categories.')
    if len(an)*len(bn)>10000:
        raise ValueError('Too many category combinations. Select genuine categorical variables.')
    obs=np.zeros((len(an),len(bn)),dtype=int)
    np.add.at(obs,(ai,bi),1)
    chi,p,df,expected=stats.chi2_contingency(obs,correction=False)
    partial=(obs-expected)**2/expected
    N=int(obs.sum())
    return dict(obs=obs, expected=expected, partial=partial, share=partial/chi*100 if chi>0 else np.zeros_like(partial),
        rows=list(map(str,an)), cols=list(map(str,bn)), N=N, excluded=len(data)-N,
        rowpct=100*obs/obs.sum(axis=1,keepdims=True), colpct=100*obs/obs.sum(axis=0,keepdims=True),
        totalpct=100*obs/N, chi=float(chi), p=float(p), df=int(df), alpha=alpha,
        critical=float(stats.chi2.isf(alpha,df)), reject=p<=alpha,
        sparse=100*np.mean(expected<5), min_expected=float(expected.min()),
        v=float(np.sqrt(chi/(N*min(len(an)-1,len(bn)-1)))))

def chi_graph(r):
    f,c,df = r['chi'],r['critical'],r['df']
    limit=max(4.,c*1.45,min(float(stats.chi2.ppf(.99,df)),c*3))
    # Use a broken-off-scale marker rather than flattening the central curve.
    shown=min(f,limit*.98)
    eps=limit/10000
    grid=np.unique(np.r_[np.linspace(eps,limit,3000),c,np.clip(f,eps,limit)])
    y=stats.chi2.pdf(grid,df)
    peak=float(np.max(y[grid>=limit*.015]))
    fig,ax=plt.subplots(figsize=(6,4.8),layout='constrained')
    ax.fill_between(grid,0,y,color='#dceee3')
    ax.fill_between(grid,0,y,where=grid>=c,color='#f2a29a')
    ax.fill_between(grid,0,y,where=grid>=f,facecolor='none',edgecolor='#245ca5',hatch='////',linewidth=0)
    ax.plot(grid,y,color='#20354b',lw=1.6)
    ax.axvline(c,color='#b43b36',ls='--',lw=1.2)
    ax.axvline(shown,color='#174f99',lw=1.5)
    ax.plot(shown,0,'v',color='#174f99',clip_on=False)
    ax.annotate(f'χ² stat = {f:.4g}'+(' (off scale)' if f>limit*.98 else ''),xy=(shown,0),xytext=(.48,-.16),textcoords='axes fraction',ha='center',color='#174f99',fontsize=10,arrowprops=dict(arrowstyle='->',color='#174f99'))
    target=min(max(f+limit*.035,eps),limit*.99)
    ax.annotate('p = '+pformat(r['p'])+(' (tail off scale)' if f>=limit else ''),xy=(target,0 if f>=limit else min(peak,stats.chi2.pdf(target,df)*.55)),xytext=(.97,.68),textcoords='axes fraction',ha='right',color='#174f99',fontsize=9,arrowprops=dict(arrowstyle='->',color='#174f99'))
    ax.annotate(f'Critical χ² = {c:.4g}',xy=(c,min(peak,stats.chi2.pdf(c,df))),xytext=(.97,.91),textcoords='axes fraction',ha='right',color='#b43b36',fontsize=9,arrowprops=dict(arrowstyle='->',color='#b43b36'))
    ax.set(xlim=(0,limit),ylim=(0,peak*1.35),ylabel='Density',xlabel='',title=f'Chi-square distribution (df = {df})')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[Patch(facecolor='#dceee3',label='Non-rejection region'),Patch(facecolor='#f2a29a',label='Rejection region'),Patch(facecolor='white',edgecolor='#245ca5',hatch='////',label='p-value area')],loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=9,ncol=1,frameon=False)
    return fig


def table_html(r, key, row, col):
    esc=lambda x:html.escape(str(x))
    detail=key=='detail'
    arr=r['obs'] if detail else r[key]
    headers=[f'{row} / {col}']+r['cols']+['Total']
    # Rank only interior cells, using unrounded percentage contributions.
    rank_colors = ['#f2a29a', '#ffd59a', '#fff2b2']
    ranked = {}
    if detail and r['chi'] > 0:
        order = np.argsort(-r['share'].ravel(), kind='stable')[:3]
        ranked = {np.unravel_index(k, r['share'].shape): color
                  for k, color in zip(order, rank_colors)}

    def detail_value(index):
        return (f'O: {int(r["obs"][index].sum()):,}<br>'
                f'E: {r["expected"][index].sum():.3f}<br>'
                f'χ²: {r["partial"][index].sum():.4f}<br>'
                f'% χ²: {r["share"][index].sum():.2f}%')

    def margin(index):
        return ('<td style="background-color:#eeeeee; color:#222; font-weight:700;">'
                + detail_value(index) + '</td>')
    out='<div style="overflow-x:auto"><table class="anova" style="min-width:'+str(max(0, len(headers)* (76 if detail else 48) if len(headers)>4 else 0))+'px"><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'
    fmt=lambda x: f'{x:,d}' if key=='obs' else f'{x:.2f}%'
    for i,name in enumerate(r['rows']):
        out+='<tr><th>'+esc(name)+'</th>'
        for j in range(len(r['cols'])):
            if detail:
                value=(f'O: {r["obs"][i,j]:,}<br>E: {r["expected"][i,j]:.3f}<br>χ²: {r["partial"][i,j]:.4f}<br>% χ²: {r["share"][i,j]:.2f}%')
            else: value=fmt(arr[i,j])
            color = ranked.get((i,j))
            style = f' style="background-color:{color}; color:#222;"' if color else ''
            out+='<td'+style+'>'+value+'</td>'
        if detail:
            out+=margin((i,slice(None)))
        else:
            total=100. if key=='rowpct' else 100*r['obs'][i].sum()/r['N'] if key in ('colpct','totalpct') else int(arr[i].sum())
            out+='<td>'+fmt(total)+'</td>'
        out+='</tr>'
    if detail:
        out+='<tr><th>Total</th>'+''.join(margin((slice(None),j)) for j in range(len(r['cols'])))+margin((slice(None),slice(None)))+'</tr>'
    else:
        totals=r['obs'].sum(axis=0)
        if key=='colpct': totals=np.full(len(totals),100.)
        elif key!='obs': totals=100*totals/r['N']
        out+='<tr><th>Total</th>'+''.join('<td>'+fmt(x)+'</td>' for x in totals)+'<td>'+fmt(r['N'] if key=='obs' else 100.)+'</td></tr>'
    return out+'</tbody></table></div>'


def profile_graph(r,row,col,by_row):
    values=r['rowpct'] if by_row else r['colpct'].T
    labels=r['rows'] if by_row else r['cols']
    series=r['cols'] if by_row else r['rows']
    fig,ax=plt.subplots(figsize=(max(6,min(18,len(labels)*.8)),4.8),layout='constrained')
    x=np.arange(len(labels)); width=.8/len(series)
    for j,name in enumerate(series):
        ax.bar(x+(j-(len(series)-1)/2)*width,values[:,j],width,label=name)
    ax.set_xticks(x,labels,rotation=30,ha='right'); ax.set_ylim(0,105)
    ax.set_ylabel('Percentage (%)'); ax.set_xlabel(str(row if by_row else col))
    ax.set_title('Row percentage profile' if by_row else 'Column percentage profile')
    ax.legend(title=str(col if by_row else row),loc='upper center',bbox_to_anchor=(.5,-.22),ncol=min(3,len(series)),fontsize=8)
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    return fig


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

    table.anova {font-size:12px;}
    table.anova th, table.anova td {padding:5px 2px;}
    table.anova th:first-child {text-align:left;}
    </style>''',unsafe_allow_html=True)
    @st.cache_data
    def sheets(raw):
        with pd.ExcelFile(io.BytesIO(raw),engine='openpyxl') as book: return book.sheet_names
    @st.cache_data
    def read_sheet(raw,sheet): return pd.read_excel(io.BytesIO(raw),sheet_name=sheet,engine='openpyxl')
    st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-size: 20pt; color: maroon;">Hypothesis Test:<br>Chi-square Test</h3>', unsafe_allow_html=True)
    st.caption('Independence of association between categorical variables')
    upload=st.file_uploader('1. Select an Excel file',type=['xlsx','xlsm'])
    if upload is None:
        st.session_state.pop('chi_result',None); st.info('Choose a workbook with column headings in the first row.'); st.stop()
    raw=upload.getvalue()
    with st.expander('Input and test settings',expanded='chi_result' not in st.session_state):
        try:
            sheet=st.selectbox('2. Select worksheet',sheets(raw)); data=read_sheet(raw,sheet)
        except Exception as exc: st.error(f'Unable to read workbook: {exc}'); st.stop()
        if len(data.columns)<2: st.warning('Two categorical variables are required.'); st.stop()
        row=st.selectbox('3a. Select row variable',list(data.columns))
        col=st.selectbox('3b. Select column variable',[c for c in data.columns if c!=row])
        st.caption('Text categories and numeric category codes are accepted. Do not select continuous measurements.')
        alpha=st.number_input('4. Level of significance (%)',min_value=.01,max_value=99.99,value=5.,step=.5,format='%.2f')/100
        key=(hashlib.sha256(raw).hexdigest(),sheet,row,col,alpha)
        if st.button('Analyse Data',type='primary',use_container_width=True):
            st.session_state.pop('chi_result',None)
            try: st.session_state['chi_result']=(key,analyse(data,row,col,alpha))
            except ValueError as exc: st.error(str(exc))
    saved=st.session_state.get('chi_result')
    if saved is None or saved[0]!=key: st.info('Select Analyse Data to generate or update the results.'); st.stop()
    r=saved[1]
    st.caption(f'{row} × {col} | Valid observations: {r["N"]:,} | Excluded: {r["excluded"]:,}')
    view=st.radio('Output options',['Metrics','Tables','Visuals','Interpretation'],horizontal=True,label_visibility='collapsed')
    if view=='Metrics':
        st.markdown('<h3 style="font-size: 17pt; color: maroon;">Chi-square Test (Independence of Association)</h3>', unsafe_allow_html=True)
        st.markdown('**H₀: No statistical association**  \n**H₁: There is a statistical association**')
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

        def metric_row(*cells):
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
            metric_row(cell('Significance level (α)', True), cell('p-value', True)),
            metric_row(cell(f'{alpha:.2%}'), cell(pformat(r['p']))),
            metric_row(cell('χ²-Critical', True), cell('χ²-statistic (χ²-stat)', True)),
            metric_row(cell(f'{r["critical"]:.5g}'), cell(f'{r["chi"]:.5g}')),
            metric_row(cell('Degrees of freedom', True), cell('Sample size (n)', True)),
            metric_row(cell(f'{r["df"]:,}'), cell(f'{r["N"]:,}')),
            metric_row(cell('Statistical conclusion', True, span=2)),
            metric_row(cell(conclusion, span=2,
                     extra=f'background-color:{conclusion_color}; color:#222; font-weight:700;')),
        ])
    elif view=='Tables':
        for title,k in [('Cross-tabulation: joint frequency counts','obs'),('Row percentage table','rowpct'),('Column percentage table','colpct'),('% of total n table','totalpct'),('Chi-square statistic table','detail')]:
            st.markdown(f'<h3 style="font-size: 20pt;">{title}</h3>', unsafe_allow_html=True); st.markdown(table_html(r,k,row,col),unsafe_allow_html=True)
        st.caption('O = observed frequency; E = expected frequency; χ² = partial chi-square; % χ² = contribution to total chi-square. Margins in percentage tables show overall sample profiles. Rounding may affect totals.')
        if r['chi'] > 0:
            st.caption('Top 3 cell contributions (% χ²): red = highest; orange = second; yellow = third. Grey cells are totals. Ties are ordered by table position.')
        st.write(f'Total χ² = {r["chi"]:.6g}')
        if r['chi']==0: st.caption('All contributions are zero; percentage contributions are undefined and displayed as zero.')
    elif view=='Visuals':
        for title,by_row in [('Multiple bar chart: row percentages',True),('Multiple bar chart: column percentages',False)]:
            st.markdown(f'<h3 style="font-size: 20pt;">{title}</h3>', unsafe_allow_html=True); fig=profile_graph(r,row,col,by_row); st.pyplot(fig); plt.close(fig)
        st.markdown('<h3 style="font-size: 20pt;">Rejection region and p-value</h3>', unsafe_allow_html=True); fig=chi_graph(r); st.pyplot(fig); plt.close(fig)
        st.caption('Green = non-rejection (acceptance) region; red = rejection region; blue hatching = p-value area. The right tail extends beyond the plot. For df = 1 the density near zero is clipped for readability.')
    else:
        st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
        if r['reject']:
            st.info(f'At the {alpha:.2%} significance level, there is statistical evidence of an association between {row} and {col} (p = {pformat(r["p"])}). The category profiles differ more than expected under independence.')
            i,j=np.unravel_index(np.argmax(r['partial']),r['partial'].shape)
            direction='higher' if r['obs'][i,j]>r['expected'][i,j] else 'lower'
            st.write(f'The largest contribution comes from {row} = {r["rows"][i]} and {col} = {r["cols"][j]}: observed {r["obs"][i,j]}, expected {r["expected"][i,j]:.2f} ({direction} than expected). This is descriptive, not a separate significance test.')
        else:
            st.info(f'At the {alpha:.2%} significance level, there is insufficient evidence of an association between {row} and {col} (p = {pformat(r["p"])}). This does not prove independence.')
        st.write(f'Cramér’s V = {r["v"]:.3f} (0 = no observed association; values closer to 1 indicate stronger association). Assess practical importance in context.')
        st.markdown('**Management Takeaway**')
        st.write('Investigate category profiles and business implications before targeting actions. Association does not establish causation.' if r['reject'] else 'Avoid assuming category differences are reliable. Consider sample size, business relevance and further data collection before changing policy.')
        st.markdown('**Assumptions and cautions**')
        st.write('Observations should be independent and representative, with one category per variable per observation. Missing or blank pairs are excluded. Pearson chi-square is calculated without continuity correction.')
    if r['min_expected']<1 or r['sparse']>20:
        st.warning(f'Expected-frequency caution: {r["sparse"]:.1f}% of cells have expected counts below 5; minimum = {r["min_expected"]:.2f}. The chi-square approximation may be unreliable. Consider an exact or simulation-based test before acting.')
    elif view=='Interpretation':
        st.caption(f'Expected-frequency check: {r["sparse"]:.1f}% below 5; minimum = {r["min_expected"]:.2f}. Conventional guideline satisfied.')

if __name__=='__main__': main()
