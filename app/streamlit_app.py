"""The web app: preferences in, ranked restaurants out (Architecture.md section 5.5).

Run from the project root, after `python scripts/build_dataset.py`:
    streamlit run app/streamlit_app.py

Safety rules for this file (edge cases P4-12, P4-15):
- Text from the model or the dataset is shown only through `pres.md_escape` and Streamlit's
  own components. It is never put into HTML.
- `unsafe_allow_html=True` is used only for fixed markup: STYLE_BLOCK, and the progress view
  built by `progress_html` from constant text and one whole number. tests/test_app.py fails
  if any other call appears.
- Errors show a friendly message; details go to the log, never to the page.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

try:
    import recommender  # noqa: F401  (installed with `pip install -e .`)
except ModuleNotFoundError:  # a host that installs only requirements.txt: use the source folder next to app/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
from pydantic import ValidationError

from recommender import presentation as pres
from recommender.config import (
    ConfigError,
    MissingCredentialsError,
    RedactingFilter,
    Settings,
    check_credentials,
    load_settings,
    prepare_environment,
)
from recommender.data import DataUnavailableError, Dataset, load_dataset
from recommender.models import (
    ANYWHERE,
    BUDGETS,
    EXTRA_LABELS,
    FREE_TEXT_MAX_CHARS,
    Preferences,
    Recommendation,
    RecommendationResponse,
)
from recommender.service import recommend

logger = logging.getLogger("recommender.app")

STYLE_BLOCK = f"<style>{Path(__file__).with_name('styles.css').read_text(encoding='utf-8')}</style>"

# The progress view: a message and three placeholder cards with the shape of a result (P4-16).
# It is ONE element on purpose. Streamlit keeps the old children of a container that is replaced
# by another container, so results would stay on screen (dimmed) during the request. A single
# element replaces them at once.
PROGRESS_HTML = """
<div class="st-progress" role="status" aria-live="polite">
  <span class="st-spinner" aria-hidden="true"></span>
  <div><strong>{headline}</strong><br><span>{detail}</span></div>
</div>
"""
SKELETON_HTML = """
<div class="sk-card" aria-hidden="true">
  <div class="sk-row"><div class="sk-bar title"></div><div class="sk-bar pill"></div></div>
  <div class="sk-bar w60"></div>
  <div class="sk-chips"><span></span><span></span><span></span></div>
  <div class="sk-bar w100"></div><div class="sk-bar w90"></div>
</div>
""" * 3

# Widget keys. Their values live in st.session_state, which is separate for each visitor (P4-19).
K_LOCATION, K_BUDGET, K_CUISINES = "pref_location", "pref_budget", "pref_cuisines"
K_RATING, K_UNRATED, K_TEXT = "pref_min_rating", "pref_include_unrated", "pref_free_text"
EXTRAS = tuple(EXTRA_LABELS)
K_SEARCH_NOW, K_OUTCOME = "search_now", "outcome"


def progress_html(ai: bool, candidates_k: int) -> str:
    """Fixed text plus one whole number (int() refuses anything else). No data or model text."""
    if ai:
        headline = "Curating your shortlist"
        detail = f"Asking the AI to rank {int(candidates_k)} restaurants. This usually takes about 7 seconds."
    else:
        headline, detail = "Ranking restaurants", "Ranking restaurants by rating."
    return PROGRESS_HTML.format(headline=headline, detail=detail) + SKELETON_HTML


def k_extra(extra: str) -> str:
    return f"pref_extra_{extra}"


# --- Start-up ---------------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading restaurant data…")
def load_services() -> tuple[Settings, Dataset]:
    """Settings and the dataset, loaded once and shared by every visitor (read-only, P2-39)."""
    prepare_environment()
    logger_ = logging.getLogger("recommender")
    if not logger_.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler.addFilter(RedactingFilter())  # a key-shaped string never reaches the server log (P6-04)
        logger_.addHandler(handler)
        logger_.setLevel(logging.INFO)
    settings = load_settings()
    check_credentials(settings)  # only stops the app when REQUIRE_GROQ_API_KEY=true (Phase 6)
    dataset = load_dataset()
    dataset.check_budget_limits(settings.budget_low_max, settings.budget_medium_max)
    if not settings.groq_api_key:  # once per server start, because this function is cached
        logger.warning(
            "GROQ_API_KEY is not set: every search will use the rule-based ranking. "
            "Set the key (see .env.example) for AI ranking, or REQUIRE_GROQ_API_KEY=true to refuse to start without it."
        )
    return settings, dataset


def start() -> tuple[Settings, Dataset]:
    try:
        return load_services()
    except MissingCredentialsError:  # a clear message: the operator must add the key (P6-04)
        logger.exception("the app could not start: the API key is required but missing")
        st.error(
            "The app is not ready: this deployment requires an AI key (`GROQ_API_KEY`), and none is set. "
            "If you run it yourself, add the key to `.env` or to your host's secrets and restart the app.",
            icon=":material/error:",
        )
    except DataUnavailableError:  # P2-37, P6-02: a fresh clone has no data yet
        logger.exception("the app could not start: no usable restaurant data")
        st.error(
            "The app is not ready: the restaurant data has not been built, or is out of date. "
            "If you run it yourself, run `python scripts/build_dataset.py` once, then reload this page.",
            icon=":material/error:",
        )
    except ConfigError:
        logger.exception("the app could not start: invalid settings")
        st.error(
            "The app is not ready: one of its settings is invalid. "
            "If you run it yourself, the server log lists every problem.",
            icon=":material/error:",
        )
    except Exception:
        logger.exception("unexpected error at start-up")
        st.error("Something went wrong while starting the app. Please try again later.", icon=":material/error:")
    st.stop()


def init_state(dataset: Dataset) -> None:
    defaults = {
        K_LOCATION: ANYWHERE,
        K_BUDGET: "medium",
        K_CUISINES: [],
        K_RATING: 3.5,
        K_UNRATED: False,
        K_TEXT: "",
        **{k_extra(e): False for e in EXTRAS},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state[K_LOCATION] not in pres.location_options(dataset):  # the data was rebuilt
        st.session_state[K_LOCATION] = ANYWHERE


# --- Page parts ---------------------------------------------------------------------------------


def render_topbar() -> None:
    with st.container(key="topbar"):  # laid out as one row by styles.css
        st.subheader("Bangalore Restaurant Recommender", anchor=False)
        st.caption("AI-ranked picks from the Zomato dataset")


def render_footer() -> None:
    with st.container(key="footer"):
        st.caption("Data is a snapshot of the Zomato dataset and covers Bangalore only. Ratings and prices may be out of date.")
        st.caption("AI-ranked picks from the Zomato dataset. Recommendations are generated for informational purposes.")


def render_form(dataset: Dataset, settings: Settings) -> bool:
    """The preferences form. Returns True when Find restaurants was pressed (P4-02: the
    inputs live in a form, so nothing runs until then)."""
    budgets = pres.budget_options(settings.budget_low_max, settings.budget_medium_max)
    with st.container(key="prefs_panel"):
        st.subheader("Your preferences", anchor=False)
        with st.form("preferences", border=False):
            st.selectbox("Location", pres.location_options(dataset), key=K_LOCATION, icon=":material/location_on:")
            st.radio("Budget (cost for two people)", list(BUDGETS), format_func=budgets.get, key=K_BUDGET)
            st.multiselect("Cuisines", dataset.cuisines(), key=K_CUISINES, placeholder="Any cuisine")
            st.slider("Minimum rating", 0.0, 5.0, step=0.1, format="%.1f ★", key=K_RATING)
            st.checkbox("Include new restaurants that aren't rated yet", key=K_UNRATED)
            st.markdown("**Extras**")
            columns = st.columns(2)
            for i, extra in enumerate(EXTRAS):
                columns[i % 2].checkbox(EXTRA_LABELS[extra].capitalize(), key=k_extra(extra))
            st.caption("Family-friendly and Quick service are guessed from the restaurant type.")
            st.text_area(
                "Anything else?",
                key=K_TEXT,
                max_chars=FREE_TEXT_MAX_CHARS,  # P4-04
                height=90,
                placeholder="e.g. a quiet place for a birthday dinner",
            )
            st.caption("Treated as a wish. The data can't confirm things like ambience or parking.")
            pressed = st.form_submit_button("Find restaurants", type="primary", icon=":material/search:", width="stretch")
    return pressed


def read_preferences() -> Preferences:
    ss = st.session_state
    return Preferences(
        location=ss[K_LOCATION],
        budget=ss[K_BUDGET],
        cuisines=list(ss[K_CUISINES]),
        min_rating=ss[K_RATING],
        include_unrated=ss[K_UNRATED],
        extras=[e for e in EXTRAS if ss[k_extra(e)]],
        free_text=ss[K_TEXT],
    )


# --- Running a search -----------------------------------------------------------------------------


def search(prefs: Preferences, dataset: Dataset, settings: Settings, slot) -> None:
    """Show the progress view in `slot`, run the request, and keep the outcome for this visitor."""
    slot.markdown(progress_html(bool(settings.groq_api_key), settings.candidates_k), unsafe_allow_html=True)
    outcome: dict = {"prefs": prefs, "response": None, "error": None}
    try:
        outcome["response"] = recommend(prefs, dataset=dataset, settings=settings)
    except Exception:  # never show a stack trace or a setting (P4-15)
        logger.exception("recommend() failed")
        outcome["error"] = "Something went wrong while finding restaurants. Please try again."
    st.session_state[K_OUTCOME] = outcome


def apply_action(action: str) -> None:
    """Button callback for a no-match suggestion: change the preference, then search again."""
    if action == "anywhere":
        st.session_state[K_LOCATION] = ANYWHERE
    elif action == "unrated":
        st.session_state[K_UNRATED] = True
    st.session_state[K_SEARCH_NOW] = True


# --- Showing results --------------------------------------------------------------------------------


def render_welcome(settings: Settings) -> None:
    st.info(
        "Choose your preferences and press **Find restaurants**. Only Bangalore is covered.",
        icon=":material/restaurant:",
    )
    if not settings.groq_api_key:  # said before the first search, not only after it (Phase 6)
        st.info(
            "**AI ranking is not set up on this server.** Results are ranked by rating and the number of votes, "
            "with a short fixed explanation for each.",
            icon=":material/info:",
        )


def render_outcome(outcome: dict, settings: Settings) -> None:
    if outcome["error"]:
        st.error(outcome["error"], icon=":material/error:")
        return
    response: RecommendationResponse = outcome["response"]
    if response.status != "ok":
        render_empty_state(response, outcome["prefs"])
        return
    render_results(response, outcome["prefs"], settings)


def render_results(response: RecommendationResponse, prefs: Preferences, settings: Settings) -> None:
    kind, label = pres.source_badge(response)
    with st.container(key="results_head"):
        head, badge = st.columns([3, 2], vertical_alignment="center")
        head.subheader("Top picks for you", anchor=False)
        head.caption(
            f"Showing {len(response.picks)} restaurant{'s' if len(response.picks) != 1 else ''} for "
            f"{pres.md_escape(pres.summary_line(prefs))}"
        )
        if kind == "ai":
            badge.markdown(f":primary-badge[:material/auto_awesome: {pres.md_escape(label)}]")
        else:
            badge.markdown(f":gray-badge[{pres.md_escape(label)}]")

    if kind == "fallback":
        headline, detail = pres.fallback_notice(response.fallback_reason)
        st.info(f"**{headline}**\n\n{detail}", icon=":material/info:")
    if response.relaxations:
        bullets = "\n".join(f"- {pres.md_escape(r.message)}" for r in response.relaxations)
        st.warning(f"**We widened your search to find enough matches**\n\n{bullets}", icon=":material/warning:")
    if note := pres.few_results_note(len(response.picks), settings.results_n):
        st.info(note, icon=":material/info:")
    if kind == "ai" and response.summary:
        with st.container(key="summary_card"):
            st.markdown(pres.md_escape(response.summary))

    for pick in response.picks:
        render_card(pick)


def render_card(pick: Recommendation) -> None:
    r = pick.restaurant
    with st.container(key=f"card_{pick.rank}"):
        left, right = st.columns([5, 3], vertical_alignment="top")
        with left:
            st.subheader(f":primary[#{pick.rank}] {pres.md_escape(r.name)}", anchor=False)
            st.caption(f":material/location_on: {pres.md_escape(pres.place_label(r))}")
        with right:
            rating = pres.md_escape(pres.rating_label(r))
            st.markdown(f":orange-badge[:material/star: {rating}]" if r.rating is not None else f":gray-badge[{rating}]")
            cost = f"**{pres.md_escape(pres.cost_label(r))}**"
            band = pres.band_label(r)
            st.markdown(cost + (f" :gray-badge[{pres.md_escape(band)}]" if band else ""))

        chips = [f":gray-badge[{pres.md_escape(c)}]" for c in r.cuisines[:6]]
        chips += [f":gray-badge[{pres.md_escape(t)}]" for t in r.rest_type[:2]]
        if chips:
            st.markdown(" ".join(chips))

        st.markdown(f"**Why it fits:** {pres.md_escape(pick.explanation)}")

        matches = []
        for match in pick.matched_preferences[:8]:
            text = pres.md_escape(match)
            matches.append(
                f":gray-badge[:material/info: {text}]" if pres.is_inferred(match)  # a guess, not a fact
                else f":green-badge[:material/check_circle: {text}]"
            )
        if matches:
            st.markdown(" ".join(matches))
        if pick.caveats:
            st.markdown("\n\n".join(f":orange-badge[:material/warning: {pres.md_escape(c)}]" for c in pick.caveats))


def empty_icon(icon: str) -> None:
    with st.container(key="empty_icon"):
        st.markdown(f":primary[{icon}]")


def render_empty_state(response: RecommendationResponse, prefs: Preferences) -> None:
    """No matches, city not covered, unknown place or cuisine (P2-08 to P2-10, P2-29)."""
    with st.container(key="empty_state"):
        if response.status == "city_not_covered":
            empty_icon(":material/travel_explore:")
            st.subheader("Only Bangalore is covered", anchor=False)
            st.markdown(pres.md_escape(response.message or ""))
            st.button(
                "Search anywhere in Bangalore", key="act_city", type="primary", icon=":material/arrow_forward:",
                on_click=apply_action, args=("anywhere",), width="stretch",
            )
            return
        empty_icon(":material/search_off:")
        st.subheader(pres.md_escape(response.message or "No restaurants found."), anchor=False)
        if response.relaxations:
            tried = "; ".join(pres.md_escape(r.message) for r in response.relaxations)
            st.caption(f"Already tried: {tried}")
        if response.suggestions:
            st.markdown("**Try one of these**")
            for i, suggestion in enumerate(pres.suggestions_with_actions(response.suggestions)):
                text = pres.md_escape(suggestion.text)
                if suggestion.action:
                    st.button(
                        text, key=f"act_{i}", icon=":material/arrow_forward:",
                        on_click=apply_action, args=(suggestion.action,), width="stretch",
                    )
                else:
                    st.caption(f":material/lightbulb: {text}")


# --- Page ----------------------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Bangalore Restaurant Recommender", page_icon=":material/restaurant:", layout="wide")
    st.markdown(STYLE_BLOCK, unsafe_allow_html=True)
    settings, dataset = start()
    init_state(dataset)

    render_topbar()
    left, right = st.columns([1, 2], gap="large")
    with left:
        pressed = render_form(dataset, settings)
    pressed = pressed or st.session_state.pop(K_SEARCH_NOW, False)

    with right:
        slot = st.empty()  # the progress view (one element) and then the results replace each other here
        if pressed:
            try:
                prefs = read_preferences()
            except ValidationError as exc:
                st.session_state[K_OUTCOME] = {
                    "prefs": None, "response": None,
                    "error": "Please check your choices: " + "; ".join(e["msg"] for e in exc.errors()),
                }
            else:
                search(prefs, dataset, settings, slot)
        outcome = st.session_state.get(K_OUTCOME)
        with slot.container():
            if outcome is None:
                render_welcome(settings)
            else:
                render_outcome(outcome, settings)
    render_footer()


main()
