"""X-Static: Statistics for Managers – multiple linear regression, numeric and categorical predictors.
Install: python -m pip install streamlit pandas numpy scipy matplotlib statsmodels openpyxl xlrd
Run: python -m streamlit run App10-mlr.py
Mobile LAN: append --server.address 0.0.0.0 and open the Network URL on your phone.
"""
import io
import hashlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from html import escape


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


def bordered(df, highlights=None, compact=False, label='Regression table'):
    import streamlit as st
    highlights = highlights or set()
    count = len(df.columns)
    # Wide matrices and coefficient tables remain scrollable on mobile.
    # ANOVA uses the other ANOVA app's compact 12px font and 5px/2px padding.
    font = 12 if compact else 14
    padding = '5px 2px' if compact else '7px 4px'
    min_width = max(0, (count-1)*55+100) if compact else (count-1)*74+110
    cell_style = CELL_STYLE.replace('padding:7px 4px', f'padding:{padding}')
    html = ('<div style="width:100%; overflow-x:auto;">'
            f'<table aria-label="{escape(label)}" style="border-collapse:collapse; table-layout:fixed; '
            f'width:100%; min-width:{min_width}px; font-size:{font}px; margin-bottom:8px;">')
    widths = [100/count]*count if count<=2 else [max(20,100/count)]+[(100-max(20,100/count))/(count-1)]*(count-1)
    html += '<colgroup>' + ''.join(f'<col style="width:{w:.3f}%">' for w in widths) + '</colgroup>'
    html += '<thead><tr>' + ''.join(
        f'<th scope="col" style="{cell_style} font-weight:700;">{escape(str(c))}</th>'
        for c in df.columns) + '</tr></thead><tbody>'
    for i, values in enumerate(df.itertuples(index=False, name=None)):
        html += '<tr>'
        for j, v in enumerate(values):
            style = 'background-color:#f2a29a;color:#222;' if (i,j) in highlights else ''
            s = ('—' if pd.isna(v) else f'{v:.4g}') if isinstance(v,(float,np.floating)) else str(v)
            html += f'<td style="{cell_style} font-weight:400; {style}">{escape(s)}</td>'
        html += '</tr>'
    st.markdown(html+'</tbody></table></div>', unsafe_allow_html=True)


def metrics_table(pairs, conclusion=None, reject=False):
    import streamlit as st
    rows = []
    for pair in pairs:
        rows.append(row(*(cell(label, True) for label, value in pair)))
        rows.append(row(*(cell(value) for label, value in pair)))
    if conclusion is not None:
        conclusion_color = '#f2a29a' if reject else '#dcefd8'
        rows.extend([
            row(cell('Statistical conclusion', True, span=2)),
            row(cell(conclusion, span=2,
                     extra=f'background-color:{conclusion_color}; color:#222; font-weight:700;')),
        ])
    st.markdown(table_html('Statistical evidence', rows, [50,50]), unsafe_allow_html=True)


def run():
    import streamlit as st
    st.set_page_config(page_title='X-Static: Statistics for Managers', layout='centered')
    # Scope the fixed bottom navigation to this app's output selector only.
    st.markdown('''<style>
    .block-container {max-width: 760px; padding-top: 2rem; padding-bottom: 7rem;}
    .st-key-mlr_output_nav div[data-testid="stRadio"] {position: fixed; bottom: 0; left: 0; right: 0; z-index: 999; background: var(--background-color, white); padding: 12px 16px max(18px, env(safe-area-inset-bottom)); border-top: 1px solid #aaa;}
    .st-key-mlr_output_nav div[data-testid="stRadio"] [role="radiogroup"] {justify-content: space-around; gap: 4px; max-width: 760px; margin: auto; flex-wrap: nowrap;}
    @media (max-width: 480px) {
     .st-key-mlr_output_nav div[data-testid="stRadio"] {padding-left: 4px; padding-right: 4px;}
     .st-key-mlr_output_nav div[data-testid="stRadio"] [role="radiogroup"] label {margin: 0; gap: 3px;}
     .st-key-mlr_output_nav div[data-testid="stRadio"] [role="radiogroup"] label p {font-size: 12px;}
    }
    </style>''', unsafe_allow_html=True)

    @st.cache_data
    def sheets(raw):
        with pd.ExcelFile(io.BytesIO(raw)) as book:
            return book.sheet_names

    @st.cache_data
    def read_sheet(raw, sheet):
        return pd.read_excel(io.BytesIO(raw), sheet_name=sheet)

    st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="font-size: 20pt; color: maroon;">Multiple Linear Regression</h3>', unsafe_allow_html=True)
    st.caption('Ordinary least squares • Numeric and categorical predictors')
    upload = st.file_uploader('1. Select an Excel file', type=['xlsx','xlsm','xls'], key='mlr_file')
    if upload is None:
        st.session_state.pop('mlr_completed', None)
        st.info('Choose a workbook with column headings in the first row.')
        return
    raw = upload.getvalue()
    with st.expander('Input and test settings', expanded='mlr_completed' not in st.session_state):
        try:
            sheet = st.selectbox('2. Select worksheet', sheets(raw), key='mlr_sheet')
            df = read_sheet(raw, sheet)
        except Exception as exc:
            st.error(f'Unable to read workbook: {exc}')
            return
        numeric = df.select_dtypes(include='number').columns.tolist()
        if not numeric:
            st.warning('At least one numeric dependent variable is required.')
            return
        yname = st.selectbox('3a. Select dependent variable (Y)', numeric, key='mlr_y')
        numeric_xs = st.multiselect('3b. Select numeric independent variables (X)',
                                    [c for c in numeric if c!=yname], key=f'mlr_x_{yname}')
        categorical_xs = st.multiselect('3c. Select categorical independent variables (X)',
                                        [c for c in df.columns if c!=yname and c not in numeric_xs],
                                        key=f'mlr_cat_{yname}')
        st.caption('Categorical variables may be text labels or numeric category codes.')
        scenario = st.text_area('Scenario', max_chars=300, height=100,
                                placeholder='e.g. Explain the factors associated with monthly sales.',
                                help='Optional: describe the business context, units or purpose (maximum 300 characters).',
                                key='mlr_scenario').strip()
        alpha = st.number_input('4. Level of significance (%)', min_value=0.1, max_value=25.0,
                                value=5.0, step=0.1, format='%.2f', key='mlr_alpha')/100
        signature = (hashlib.sha256(raw).hexdigest(),sheet,yname,tuple(numeric_xs),
                     tuple(categorical_xs),alpha,scenario)
        if st.button('Analyse Data', type='primary', use_container_width=True, key='mlr_analyse'):
            st.session_state['mlr_completed'] = signature

    if st.session_state.get('mlr_completed') != signature:
        st.info('Select Analyse Data to generate or update the results.')
        return
    if set(numeric_xs) & set(categorical_xs):
        st.warning('Select each independent variable only once.'); return
    if not numeric_xs and not categorical_xs:
        st.warning('Select at least one independent variable.'); return
    raw = df[[yname]+numeric_xs+categorical_xs].replace([np.inf,-np.inf],np.nan).dropna()
    if raw.empty:
        st.error('No complete observations remain.'); return
    data = raw[[yname]+numeric_xs].astype(float).copy()
    xs = list(numeric_xs)
    coding_schemes = []
    dummy_info = {}
    used = set(df.columns) | {'Intercept', 'Category', 'Base category'}
    for c in categorical_xs:
        levels = list(pd.unique(raw[c]))
        try:
            levels = sorted(levels)
        except TypeError:
            levels = sorted(levels, key=lambda v: (type(v).__name__, str(v)))
        if len(levels)<2:
            st.error(f'{c}: at least two categories are required among complete observations.'); return
        base = levels[0]
        scheme = pd.DataFrame({'Category': levels, 'Base category': ['Yes']+['No']*(len(levels)-1)})
        for level in levels[1:]:
            stem = f'{c} [{level}]'
            name = stem
            suffix = 2
            while name in used:
                name = f'{stem} ({suffix})'; suffix += 1
            used.add(name)
            data[name] = (raw[c] == level).astype(float)
            scheme[name] = [int(v == level) for v in levels]
            xs.append(name)
            dummy_info[name] = (c, level, base)
        coding_schemes.append((c, base, scheme))
    n,k = len(data),len(xs)
    if n<=k+1:
        st.error('Insufficient complete observations: n must exceed k + 1.'); return
    if any(data[c].nunique()<2 for c in data):
        st.error('All selected variables must have nonzero variation.'); return
    y = data[yname]
    # Use array design to avoid collision with an Excel column named const.
    X = sm.add_constant(data[xs].to_numpy(),has_constant='add')
    if np.linalg.matrix_rank(X)<k+1:
        st.error('Perfect multicollinearity: remove redundant independent variables.'); return
    fit = sm.OLS(y.to_numpy(),X).fit()
    if fit.mse_resid <= np.finfo(float).eps * np.var(y):
        st.error('The model fits essentially perfectly; residual-based inference is not reliable.'); return
    dfr,dfe = int(fit.df_model),int(fit.df_resid)
    fcrit = stats.f.ppf(1-alpha,dfr,dfe)
    p = float(fit.f_pvalue)
    reject = p<alpha
    residuals = fit.resid / np.sqrt(fit.mse_resid)
    out = np.abs(residuals)>3
    st.caption(f'Complete observations: {n}; excluded rows: {len(df)-n}. Ordinary least squares with an intercept.')
    with st.container(key='mlr_output_nav'):
        view = st.radio('Output options', ['Metrics','Tables','Visuals','Interpretation'],
                        horizontal=True, label_visibility='collapsed', key='mlr_output_view')
    if view == 'Metrics':
        st.markdown('<h3 style="font-size: 17pt; color: maroon;">Multiple Linear Regression</h3>', unsafe_allow_html=True)
        st.markdown('<h4 style="font-size: 16pt;">Hypothesis formulation</h4>', unsafe_allow_html=True)
        # Left-aligned compact hypothesis lines, with proper subscripts.
        betas = ' = '.join(f'β<sub>{i}</sub>' for i in range(1,k+1))
        st.markdown(f'<strong>H₀: {betas} = 0</strong><br>'
                    '<strong>H₁: At least one β<sub>i</sub> ≠ 0</strong>', unsafe_allow_html=True)
        st.markdown('<h4 style="font-size: 16pt;">Statistical evidence</h4>', unsafe_allow_html=True)
        conclusion = ('Reject H₀ – overall model statistically significant.' if reject else
                      'Do not reject H₀ – insufficient evidence of overall model significance.')
        metrics_table([
            (('R-square',f'{fit.rsquared:.4f}'),('Adjusted R-square',f'{fit.rsquared_adj:.4f}')),
            (('Significance level (α)',f'{alpha:.2%}'),('p-value',f'{p:.4g}')),
            (('F-Critical',f'{fcrit:.4f}'),('F-statistic (F-stat)',f'{fit.fvalue:.4f}')),
            (('df(num), df(denom)',f'{dfr}, {dfe}'),('Sample size (n)',f'{n:,}')),
        ], conclusion, reject)
    elif view=='Tables':
        st.markdown('<h3 style="font-size: 20pt;">Table 1: Correlation matrix</h3>', unsafe_allow_html=True)
        st.caption('Swipe wide tables horizontally to see additional columns on a mobile screen.')
        cols = [yname]+xs
        corr = data.corr()
        marks=set()
        for i in range(len(cols)):
            for j in range(i+1,len(cols)):
                if stats.pearsonr(data[cols[i]],data[cols[j]])[1]<alpha:
                    marks.update([(i,j+1),(j,i+1)])
        bordered(corr.rename_axis('Variable').reset_index(), marks, label='Correlation matrix')
        st.caption('Red: significant two-sided Pearson correlation at the selected significance level; unadjusted for multiple comparisons.')
        st.markdown('<h3 style="font-size: 20pt;">Table 2: ANOVA – overall model</h3>', unsafe_allow_html=True)
        anova = pd.DataFrame([['Regression',dfr,fit.ess,fit.ess/dfr,fit.fvalue,fcrit,p],['Residual',dfe,fit.ssr,fit.mse_resid,np.nan,np.nan,np.nan],['Total',n-1,fit.centered_tss,np.nan,np.nan,np.nan,np.nan]],columns=['Variation source','df','SS','MS','F-Stat','F-crit','p-value'])
        bordered(anova, {(0,6)} if reject else set(), compact=True, label='ANOVA – overall model')
        st.markdown('<h3 style="font-size: 20pt;">Table 3: Regression coefficients</h3>', unsafe_allow_html=True)
        ci=fit.conf_int(alpha=.05)
        coef=pd.DataFrame({'Variable':['Intercept']+xs,'Coeff':fit.params,'Std error':fit.bse,'t-stat':fit.tvalues,'p-value':fit.pvalues,'Lower 95%':ci[:,0],'Upper 95%':ci[:,1]})
        bordered(coef, {(i,j) for i in range(1,k+1) if fit.pvalues[i]<alpha for j in range(7)}, label='Regression coefficients')
        st.caption('Red: significant independent variable at the selected level. Confidence intervals are always 95%.')
        equation = f'{yname} = {fit.params[0]:.5g}' + ''.join(f' {b:+.5g} × {x}' for x,b in zip(xs,fit.params[1:]))
        st.markdown(f"**{equation}**")
        if coding_schemes:
            st.markdown('<h3 style="font-size: 20pt;">Table 4: Binary coding schemes</h3>', unsafe_allow_html=True)
            st.caption('Each categorical variable with k observed categories uses k − 1 dummy variables. The base category is coded zero across all its dummy variables.')
            for c, base, scheme in coding_schemes:
                st.write(f'{c} — Base category: {base}')
                bordered(scheme, label=f'Binary coding scheme – {c}')
    elif view=='Visuals':
        st.markdown('<h3 style="font-size: 20pt;">Scatterplots</h3>', unsafe_allow_html=True)
        st.caption('Light red correlation box: statistically significant Pearson correlation at the 5% level (two-sided test).')
        for x in xs:
            fig,ax=plt.subplots(figsize=(6,3.8), layout='constrained')
            ax.scatter(data[x],y,alpha=.7,color='#5186ba')
            # Pearson correlation and two-sided significance test at 5%.
            r, corr_p = stats.pearsonr(data[x], y)
            ax.text(0.97, 0.97, f'r = {r:.3f}',
                    transform=ax.transAxes, ha='right', va='top',
                    fontsize=11, color='black', zorder=10,
                    bbox=dict(boxstyle='round,pad=0.4',
                              facecolor='#f2a29a' if corr_p < 0.05 else 'white',
                              edgecolor='gray', alpha=1.0))
            ax.set(xlabel=str(x),ylabel=str(yname),title=f'{yname} versus {x}')
            ax.spines[['top','right']].set_visible(False)
            st.pyplot(fig); plt.close(fig)
        st.markdown('<h3 style="font-size: 20pt;">Standardized residual plots</h3>', unsafe_allow_html=True)
        st.caption('Residual = observed Y minus predicted Y. Standardized by the residual standard error. Red points exceed ±3; potential outliers, not automatic exclusions.')
        for x in xs:
            fig,ax=plt.subplots(figsize=(6,3.8), layout='constrained')
            ax.scatter(data[x].to_numpy()[~out],residuals[~out],alpha=.7,color='#5186ba')
            if out.any(): ax.scatter(data[x].to_numpy()[out],residuals[out],color='red',label='Potential outlier',zorder=5); ax.legend()
            for z in range(-3,4):
                ax.axhline(z,color='gray' if z else 'black',linestyle='--' if z else '-',linewidth=.8)
            ax.set_ylim(min(-3.4,float(residuals.min())-.3),max(3.4,float(residuals.max())+.3))
            ax.set(xlabel=str(x),ylabel='Standardized residual',title=f'Residuals versus {x}')
            ax.spines[['top','right']].set_visible(False)
            st.pyplot(fig); plt.close(fig)
    elif view=='Interpretation':
        st.markdown('<h3 style="font-size: 20pt;">Management interpretation</h3>', unsafe_allow_html=True)
        if scenario:
            st.markdown('**Scenario supplied by the user**')
            st.write(scenario)
        st.write(f'The model uses {k} explanatory terms (numeric variables and any dummy variables) to understand {yname}, based on {n} complete observations. It explains {fit.rsquared:.1%} of the observed variation in {yname}. Adjusted R-square is {fit.rsquared_adj:.4f}, accounting for model size.')
        st.info(f'The overall F-test gives p = {p:.4g} at the {alpha:.2%} significance level. '+('There is evidence that at least one predictor is associated with the outcome.' if reject else 'There is insufficient evidence that the predictors jointly improve on an intercept-only model.'))
        st.markdown('**Individual explanatory variables**')
        for x,b,pv in zip(xs,fit.params[1:],fit.pvalues[1:]):
            if x in dummy_info:
                c, level, base = dummy_info[x]
                st.write(f'{c}: category {level} has a predicted {yname} {abs(b):.4g} units {"higher" if b>=0 else "lower"} than base category {base}, holding other predictors constant. '+('Statistically significant' if pv<alpha else 'Not statistically significant')+f' (p = {pv:.4g}).')
            else:
                st.write(f'{x}: a one-unit increase is associated with a {abs(b):.4g}-unit {"increase" if b>=0 else "decrease"} in predicted {yname}, holding other predictors constant. '+('Statistically significant' if pv<alpha else 'Not statistically significant')+f' (p = {pv:.4g}).')
        st.markdown('**Assumptions and cautions**')
        st.write(f'{int(out.sum())} observations have absolute standardized residuals greater than 3. Review these observations and inspect plots for curvature, unequal spread and unusual patterns. Check independence, approximate residual normality for inference, and multicollinearity before relying on the tests.')
        st.markdown('**Management Takeaway**')
        st.write(('Use the significant overall model as a starting point for identifying relevant business factors, subject to diagnostic checks and validation.' if reject else 'Review the choice of explanatory variables and data quality before relying on this model for decisions.')+' Associations do not establish causation; validate predictive accuracy on new data before forecasting.')


def main():
    # Retain run() for the menu controller and also support main()-based launchers.
    run()


if __name__ == '__main__':
    run()
