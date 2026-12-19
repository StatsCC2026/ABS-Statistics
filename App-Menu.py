"""X-Static main menu — beta 3. Run with: streamlit run App-Menu.py"""
from pathlib import Path
import runpy
from importlib.metadata import version
from packaging.version import Version
import streamlit as st

# Change these filenames as individual analysis apps are revised.
TECHNIQUES = {
    'X-Static: Descriptive Statistics: Numerical Data': 'App1-DS-Num.py',
    'X-Static: Descriptive Statistics: Categorical Data': 'App2-DS-Cat.py',
    'X-Static: Hypothesis Test: Single Mean': 'App3-HT1-Mean.py',
    'X-Static: Hypothesis Test: Single Proportion': 'App4-HT1-Prop.py',
    'X-Static: One Factor Anova': 'App5-An1.py',
    'X-Static: Chi-Square - Independence of Association': 'App6-Chi.py',
    'X-Static: Hypothesis Test: Two Means': 'App7-Mean2.py',
    'X-Static: Hypothesis Test: Matched Pairs': 'App8-MP.py',
    'X-Static: Hypothesis Test: Two Proportions': 'App9-Prop2.py',
    'X-Static: Regression and Correlations Analysis': 'App10-mlr.py'
}
BASE = Path(__file__).resolve().parent

# Each displayed radio has its own widget key, but all share one selection.
MENU_ROWS = [
    ('Descriptive Statistics', None),
    (('Numeric Data', 'X-Static: Descriptive Statistics: Numerical Data'),
     ('Categorical Data', 'X-Static: Descriptive Statistics: Categorical Data')),
    ('Hypothesis Test', None),
    (('Single Mean', 'X-Static: Hypothesis Test: Single Mean'),
     ('Single Proportion', 'X-Static: Hypothesis Test: Single Proportion')),
    (('Two Means', 'X-Static: Hypothesis Test: Two Means'),
     ('Two Proportions', 'X-Static: Hypothesis Test: Two Proportions')),
    (('Matched Pairs', 'X-Static: Hypothesis Test: Matched Pairs'),
     ('One Factor Anova', 'X-Static: One Factor Anova')),
    (('Chi-Square - Independence of Association', 'X-Static: Chi-Square - Independence of Association'),),
    ('Modelling', None),
    (('Regression and Correlation Analysis', 'X-Static: Regression and Correlations Analysis'),),
]
RADIO_KEYS = {technique: f'menu_radio_{i}' for i, technique in enumerate(TECHNIQUES)}


def choose_technique(technique):
    st.session_state.menu_selection = technique
    for other, key in RADIO_KEYS.items():
        if other != technique:
            st.session_state[key] = None


def render_menu():
    st.session_state.setdefault('menu_selection', None)
    # Scope styling to this menu only. Place the radio circle after its label.
    st.markdown("""<style>
    .st-key-technique_menu [data-testid="stRadio"] label[data-baseweb="radio"] {
        flex-direction: row-reverse;
        justify-content: flex-end;
        gap: 0.75rem;
        margin: 0;
    }
    
    .st-key-technique_menu [data-testid="stRadio"] label,
    .st-key-technique_menu [data-testid="stRadio"] label div,
    .st-key-technique_menu [data-testid="stRadio"] label span,
    .st-key-technique_menu [data-testid="stRadio"] label p {
        font-size: 12pt !important;
    }

    .st-key-technique_menu [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
        transform: scale(1.35);
        flex-shrink: 0;
        outline: 1px solid currentColor;
        outline-offset: 1px;
        border-radius: 50%;
    }
    .st-key-menu_select_heading {background-color: #fff4bf; color: #222;}
    .st-key-menu_descriptive_heading, .st-key-menu_hypothesis_heading {background-color: #dcefd8; color: #222;}
    .st-key-menu_modelling_heading {background-color: #dcefd8; color: #222;}    
    .st-key-menu_select_heading p, .st-key-menu_descriptive_heading p,
    .st-key-menu_hypothesis_heading p, .st-key-menu_modelling_heading p {color: #222;}

    /* Retain two columns on mobile devices */
    @media screen and (max-width: 768px) {

        .st-key-technique_menu [data-testid="stHorizontalBlock"] {
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            gap: 0.4rem !important;
        }

        .st-key-technique_menu [data-testid="stColumn"] {
            flex: 1 1 0 !important;
            width: 0 !important;
            min-width: 0 !important;
        }

        .st-key-technique_menu [data-testid="stRadio"] label {
            gap: 0.3rem !important;
        }

        .st-key-technique_menu [data-testid="stRadio"] label p {
            font-size: 10pt !important;
            white-space: normal !important;
        }
    }
    
    </style>""", unsafe_allow_html=True)
    # Restore widget state after returning from an analysis screen.
    for row in MENU_ROWS:
        if row[1:] == (None,):
            continue
        for label, technique in row:
            st.session_state.setdefault(RADIO_KEYS[technique],
                label if st.session_state.menu_selection == technique else None)
    with st.container(key='technique_menu'):
        for row in MENU_ROWS:
            if row[1:] == (None,):
                heading_key = {"Descriptive Statistics": "menu_descriptive_heading",
                               "Hypothesis Test": "menu_hypothesis_heading",
                               "Modelling": "menu_modelling_heading"}[row[0]]
                with st.container(border=True, key=heading_key):
                    st.markdown(f'<p style="font-size: 13pt; font-weight: bold;">{row[0]}</p>', unsafe_allow_html=True)
                    # st.markdown(f'**{row[0]}**')
                continue
            columns = st.columns(len(row), gap='small') if len(row) > 1 else [st.container()]
            for column, (label, technique) in zip(columns, row):
                with column:
                    with st.container(border=True):
                        st.radio(label, [label], index=None,
                                 key=RADIO_KEYS[technique],
                                 label_visibility='collapsed',
                                 on_change=choose_technique, args=(technique,))
    return st.session_state.menu_selection

def return_to_menu():
    """Start a fresh analysis session, retaining only controller defaults."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.menu_active_app = None
    st.session_state.menu_exited = False
    st.session_state.menu_selection = None
    for key in RADIO_KEYS.values():
        st.session_state[key] = None


def run_analysis(active):
    """Render navigation before executing any child, including st.stop paths."""
    st.markdown("""<style>
    .st-key-xstatic_return_bar {
        position: sticky;
        top: 3.75rem;
        z-index: 1000;
        background: var(--background-color, white);
        padding: 0.35rem 0;
    }
    .st-key-menu_return button p {
        font-size: 15pt !important;
        font-weight: bold !important;
    }
    .st-key-menu_return button {
        background-color: #fff4bf !important;
        color: #222 !important;
    }
    </style>""", unsafe_allow_html=True)
    with st.container(key='xstatic_return_bar'):
        st.button('← Return to Main Menu', key='menu_return',
                  on_click=return_to_menu, use_container_width=True)
    target = BASE / active
    if active not in TECHNIQUES.values() or not target.is_file():
        st.error(f'Analysis file not available: {active}')
        return
    try:
        runpy.run_path(str(target), run_name='__main__')
    except Exception as exc:
        st.error(f'Unable to run {active}: {exc}')


def main():
    # Modern Streamlit permits repeated, additive set_page_config calls.
    # Child apps may retain their standalone page configuration.
    if Version(version('streamlit')) < Version('1.49.0'):
        st.error('Please upgrade Streamlit: python -m pip install --upgrade streamlit')
        return
    st.set_page_config(page_title='X-Static: Statistics for Managers',
                       layout='centered')
    st.session_state.setdefault('menu_active_app', None)
    st.session_state.setdefault('menu_exited', False)
    if st.session_state.menu_exited:
        st.info('You have exited the main menu.')
        if st.button('Reopen Menu'):
            st.session_state.menu_exited = False
            st.rerun()
        return
    active = st.session_state.menu_active_app
    if active:
        run_analysis(active)
        return

    st.markdown("""
    <h1 style="font-size: 25pt;">
        <span style="font-size: 28pt; color: #800000; font-weight: bold;">X-Static</span><br>
        Statistics for Managers
    </h1>
    """, unsafe_allow_html=True)
    
    # st.markdown('<h1 style="font-size: 25pt;">X-Static:<br>Statistics for Managers</h1>', unsafe_allow_html=True)
    # st.markdown('## **X-Static: Statistics for Managers**')
    st.caption('Statistical Analysis Menu | Beta Version 3.0')
    st.divider()
    with st.container(border=True, key='menu_select_heading'):
        st.markdown('<h3 style="font-size: 16pt;">Select a Statistical Technique</h3>', unsafe_allow_html=True)
    #    st.markdown('**Select a Statistical Technique**')
    selected = render_menu()
    if selected:
        st.caption(f'Selected: {selected}')
    st.markdown("""<style>.st-key-proceed_analysis button p {font-size: 13pt; font-weight: bold;}
    .st-key-exit_button button p {font-size: 13pt; font-weight: bold;}</style>""", unsafe_allow_html=True)    
    if st.button('Proceed to Analysis', type='primary', use_container_width=True, disabled=selected is None,key='proceed_analysis'):
        filename = TECHNIQUES[selected]
        if (BASE / filename).is_file():
            st.session_state.menu_active_app = filename
            st.rerun()
        else:
            st.warning(f'{filename} is not yet available. Place the analysis app in the same folder as this menu, or update TECHNIQUES in the menu code.')
    if st.button('Exit', use_container_width=True, key='exit_button'):
        st.session_state.menu_exited = True
        st.rerun()
    st.divider()
    # st.caption('**X-Static | AI-assisted Data Analytics for Managers**')
    st.markdown('<p style="font-size: 12pt; font-weight: bold;">X-Static | AI-assisted Data Analytics for Managers</p>', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
