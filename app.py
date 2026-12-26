"""Aspect Lens -- Review Intelligence Console

Mini-project AI-03: Customer Review Sentiment Analyzer, built as a small
"signal console" rather than a default upload-table-chart template:
tabbed workflow, a custom dark/amber/teal theme (not the default
green=good/red=bad palette), a diverging aspect chart, and an in-app
audit tab that surfaces the Responsible-AI checklist and test log
instead of leaving them as files nobody opens.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.ai import classify_reviews, get_client, summarise_complaints
from core.analytics import (
    aspect_sentiment_table,
    rating_distribution,
    rating_sentiment_mismatches,
    reviews_per_product,
)
from core.pii import scrub_pii

load_dotenv()

REQUIRED_COLUMNS = ["review_id", "product", "rating", "review_text", "review_date"]
APP_DIR = Path(__file__).resolve().parent

COLOR_POSITIVE = "#2DD4BF"  # teal
COLOR_NEGATIVE = "#E3883D"  # amber
COLOR_NEUTRAL = "#9FAAC2"   # slate -- deliberately not the default green/red sentiment palette

st.set_page_config(
    page_title="Aspect Lens | Review Intelligence Console",
    page_icon="\U0001F52D",  # crystal ball, stands in for "lens"
    layout="wide",
)

# ---------------------------------------------------------------- styling --
st.markdown(
    """
    <style>
    .alens-header {
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        background: linear-gradient(120deg, #1B2030 0%, #22283B 60%, #2B2416 100%);
        border: 1px solid #2B3245;
        margin-bottom: 1.2rem;
    }
    .alens-header h1 { margin: 0; font-size: 1.55rem; color: #ECEFF4; }
    .alens-header p { margin: 0.3rem 0 0 0; color: #9FAAC2; font-size: 0.95rem; }
    .alens-pill {
        display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; letter-spacing: 0.02em;
    }
    .pill-positive { background: rgba(45, 212, 191, 0.18); color: #2DD4BF; }
    .pill-neutral  { background: rgba(159, 170, 194, 0.18); color: #9FAAC2; }
    .pill-negative { background: rgba(227, 136, 61, 0.22); color: #E3883D; }
    .alens-card {
        background: #171C28; border: 1px solid #262D3D; border-radius: 12px;
        padding: 0.9rem 1.1rem; margin-bottom: 0.8rem;
    }
    .alens-metric-value { font-size: 1.55rem; font-weight: 700; color: #ECEFF4; }
    .alens-metric-label { font-size: 0.78rem; color: #9FAAC2; text-transform: uppercase; letter-spacing: 0.04em; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="alens-header">
        <h1>\U0001F52D Aspect Lens -- Review Intelligence Console</h1>
        <p>Upload a review export, split it into aspect-level signal, and surface the top complaints per
        product -- without ever asking the model to count anything.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------- session state --
st.session_state.setdefault("labelled_df", None)
st.session_state.setdefault("unresolved_ids", [])


def _metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="alens-card"><div class="alens-metric-label">{label}</div>'
        f'<div class="alens-metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _sentiment_pill(value: str) -> str:
    cls = {"Positive": "pill-positive", "Neutral": "pill-neutral", "Negative": "pill-negative"}.get(
        value, "pill-neutral"
    )
    return f'<span class="alens-pill {cls}">{value}</span>'


def _styled_bar(series: pd.Series, x_title: str, color: str) -> alt.Chart:
    data = series.reset_index()
    data.columns = [x_title, "count"]
    return (
        alt.Chart(data)
        .mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(x=alt.X(f"{x_title}:N", sort=None, title=None), y=alt.Y("count:Q", title="count"))
        .properties(height=220)
    )


tab_intake, tab_signal, tab_digest, tab_audit = st.tabs(
    ["\U0001F4E5 Intake", "\U0001F50E Signal Breakdown", "\U0001F5D2\uFE0F Complaint Digest", "\U0001F9EA Test & Audit"]
)

# ------------------------------------------------------------------- intake --
with tab_intake:
    st.markdown("#### 1. Bring in a review export")
    uploaded = st.file_uploader(
        "CSV with review_id, product, rating, review_text, review_date", type=["csv"]
    )
    sample_path = APP_DIR / "data" / "product_reviews.csv"
    use_sample = st.toggle("Use the bundled sample dataset instead", value=uploaded is None)

    df_raw = None
    if uploaded is not None and not use_sample:
        try:
            df_raw = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read that file as CSV: {exc}")
    elif use_sample:
        if sample_path.exists():
            df_raw = pd.read_csv(sample_path)
            st.caption(f"Using the bundled sample at `data/product_reviews.csv` ({len(df_raw)} rows).")
        else:
            st.error("Bundled sample not found -- run `python scripts/generate_dataset.py` first.")

    if df_raw is not None:
        missing = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
        if missing:
            st.error(
                "This file is missing required column(s): "
                + ", ".join(f"`{c}`" for c in missing)
                + f". Expected columns: {', '.join(REQUIRED_COLUMNS)}."
            )
            df_raw = None
        elif df_raw.empty:
            st.error("The file parsed fine but has zero rows.")
            df_raw = None

    if df_raw is not None:
        st.markdown("#### 2. Preview")
        st.dataframe(df_raw.head(20), use_container_width=True, height=260)

        c1, c2, c3 = st.columns(3)
        with c1:
            _metric_card("Rows", str(len(df_raw)))
        with c2:
            _metric_card("Products", str(df_raw["product"].nunique()))
        with c3:
            _metric_card("Avg. rating", f"{df_raw['rating'].mean():.2f}")

        colA, colB = st.columns(2)
        with colA:
            st.markdown("**Rating distribution** (pandas, not the LLM)")
            st.altair_chart(
                _styled_bar(rating_distribution(df_raw), "rating", COLOR_NEGATIVE), use_container_width=True
            )
        with colB:
            st.markdown("**Reviews per product** (pandas, not the LLM)")
            st.altair_chart(
                _styled_bar(reviews_per_product(df_raw), "product", COLOR_POSITIVE), use_container_width=True
            )

        st.markdown("#### 3. Run the AI pass")
        st.caption(
            "Reviews are scrubbed for emails/phone numbers/names, then sent to Groq in small batches "
            "(never the whole file in one prompt). Any reply that isn't exactly Positive/Neutral/Negative "
            "in valid JSON is rejected and re-requested automatically -- never hand-corrected."
        )
        client_ready = get_client() is not None
        if not client_ready:
            st.warning("No GROQ_API_KEY found in `st.secrets` or `.env` -- add one to enable the AI pass.")
        run = st.button("Classify reviews \u25B8", type="primary", disabled=not client_ready)

        if run:
            rows = [
                {"review_id": str(r.review_id), "review_text": scrub_pii(str(r.review_text))}
                for r in df_raw.itertuples()
            ]
            progress = st.progress(0.0, text="Classifying...")

            def _tick(done: int, total: int) -> None:
                progress.progress(done / total, text=f"Classifying... {done}/{total}")

            try:
                results, unresolved, api_errors = classify_reviews(rows, progress_callback=_tick)
            except RuntimeError as exc:
                st.error(str(exc))
                results, unresolved, api_errors = {}, [r["review_id"] for r in rows], []
            progress.empty()

            labelled = df_raw.copy()
            labelled["review_id"] = labelled["review_id"].astype(str)
            labelled["sentiment"] = labelled["review_id"].map(
                lambda rid: results.get(rid, {}).get("sentiment", "Unparsed")
            )
            labelled["reason"] = labelled["review_id"].map(lambda rid: results.get(rid, {}).get("reason", ""))
            labelled["aspects"] = labelled["review_id"].map(lambda rid: results.get(rid, {}).get("aspects", []))
            labelled["aspects_json"] = labelled["aspects"].apply(lambda a: json.dumps(a, ensure_ascii=False))

            st.session_state["labelled_df"] = labelled
            st.session_state["unresolved_ids"] = unresolved

            if api_errors:
                st.error(
                    "The Groq API returned an error on at least one batch:\n\n"
                    + "\n".join(f"- {e}" for e in api_errors)
                )
            if unresolved:
                shown = ", ".join(unresolved[:10]) + ("..." if len(unresolved) > 10 else "")
                st.warning(
                    f"{len(unresolved)} review(s) never returned a valid label after retries and are marked "
                    f"'Unparsed' rather than guessed: {shown}"
                )
            st.success("Done -- see the Signal Breakdown tab.")

# ------------------------------------------------------------ signal tab --
with tab_signal:
    labelled = st.session_state["labelled_df"]
    if labelled is None:
        st.info("Run the AI pass on the Intake tab first.")
    else:
        st.markdown("#### Results table")
        display_cols = ["review_id", "product", "rating", "review_text", "sentiment", "reason", "aspects_json"]
        show_df = labelled[display_cols].rename(columns={"aspects_json": "aspects"})
        st.dataframe(show_df, use_container_width=True, height=360)

        st.download_button(
            "\u2B07 Download results as CSV",
            data=show_df.to_csv(index=False).encode("utf-8"),
            file_name="labelled_reviews.csv",
            mime="text/csv",
        )

        st.markdown("#### Aspect-wise sentiment (diverging view)")
        pivot = aspect_sentiment_table(labelled)
        if pivot.empty:
            st.caption("No aspects were extracted yet.")
        else:
            melted = pivot.melt(
                id_vars=["aspect", "net_score"],
                value_vars=["Positive", "Neutral", "Negative"],
                var_name="sentiment",
                value_name="count",
            )
            melted = melted[melted["sentiment"] != "Neutral"].copy()
            melted["signed_count"] = melted.apply(
                lambda r: r["count"] if r["sentiment"] == "Positive" else -r["count"], axis=1
            )
            chart = (
                alt.Chart(melted)
                .mark_bar()
                .encode(
                    y=alt.Y("aspect:N", sort=pivot["aspect"].tolist(), title=None),
                    x=alt.X("signed_count:Q", title="Negative <- reviews -> Positive"),
                    color=alt.Color(
                        "sentiment:N",
                        scale=alt.Scale(domain=["Positive", "Negative"], range=[COLOR_POSITIVE, COLOR_NEGATIVE]),
                        legend=alt.Legend(title=None),
                    ),
                    tooltip=["aspect", "sentiment", "count"],
                )
                .properties(height=32 * max(len(pivot), 1))
            )
            st.altair_chart(chart, use_container_width=True)

        st.markdown("#### Rating vs. AI sentiment mismatches")
        mismatches = rating_sentiment_mismatches(labelled)
        st.caption(
            f"{len(mismatches)} of {len(labelled)} reviews have a star rating that points one way and an AI "
            "sentiment that points another (e.g. a 5-star review the model still read as Negative). This is "
            "reporting only -- the AI label is never overwritten based on the star rating."
        )
        if not mismatches.empty:
            st.dataframe(mismatches, use_container_width=True, height=240)

# ----------------------------------------------------------- digest tab --
with tab_digest:
    labelled = st.session_state["labelled_df"]
    if labelled is None:
        st.info("Run the AI pass on the Intake tab first.")
    else:
        st.markdown("#### Top 3 complaints for a product")
        product = st.selectbox("Product", sorted(labelled["product"].unique()))
        if st.button("Summarise complaints \u25B8"):
            negatives = labelled[(labelled["product"] == product) & (labelled["sentiment"] == "Negative")]
            texts = [scrub_pii(t) for t in negatives["review_text"].tolist()]
            if not texts:
                st.info(f"No reviews were classified Negative for {product} -- nothing to summarise.")
            else:
                complaints: list[str] = []
                try:
                    complaints = summarise_complaints(product, texts)
                except RuntimeError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Groq API error while summarising complaints: {type(exc).__name__}: {exc}")
                if complaints:
                    for i, c in enumerate(complaints, 1):
                        st.markdown(f"**{i}.** {c}")
                else:
                    st.warning("The model didn't return a usable complaint summary for this product.")

# ------------------------------------------------------------- audit tab --
with tab_audit:
    st.markdown("#### Responsible AI checklist")
    st.markdown(
        "- Reviews are run through `core/pii.py` to strip emails, phone numbers, and greeted/signed-off "
        "names before anything leaves the app.\n"
        "- The bundled sample dataset (`data/product_reviews.csv`) is synthetic, generated by "
        "`scripts/generate_dataset.py` from a fixed seed -- no real customers, no real personal data.\n"
        "- Every sentiment label is checked against the fixed three-value set, and every aspect against the "
        "fixed five-value set, before it's trusted; anything else is rejected and re-requested, never "
        "hand-corrected (see `core/ai.py::_validate_item`).\n"
        "- All counts, averages, and the rating/sentiment mismatch table are computed with pandas in "
        "`core/analytics.py` -- the LLM is never asked to count anything."
    )
    st.markdown("#### Test log")
    test_log_path = APP_DIR / "test-log.md"
    if test_log_path.exists():
        st.markdown(test_log_path.read_text(encoding="utf-8"))
    else:
        st.caption("test-log.md not found.")
