import altair as alt
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_filter as sf

selected = sf.species_sidebar()

CLASS_ORDER = ["Rural", "Suburban", "Urban"]
CLASS_COLORS = ["#2a9d8f", "#e9c46a", "#e76f51"]
MONTH_NAMES = {1: "Jan", 5: "May", 10: "Oct"}
MONTH_ORDER = ["Jan", "May", "Oct"]


st.title("Texas Bird Explorer")
st.markdown(
    "#### How does the timing of species observations vary between urban and rural ZIP codes?"
)
st.write(
    "Urban and rural areas have very different total report counts, so the main chart compares "
    "each area type's share of its own sightings. The dataset covers January, May, and October "
    "2024 rather than every month of the year."
)

sf.banner(selected)

# Load sightings and prepare the monthly summaries directly on this page.
bird_columns = ("species", "month", "density", "zip_count")
if selected:
    birds = sf.species_rows(tuple(selected), bird_columns)
else:
    birds = pd.read_parquet(
        "gs://cs329e-fall2026rocketlabs/processed/birddb_enriched.parquet",
        columns=list(bird_columns),
    )
birds = birds.dropna(subset=["zip_count", "month", "density", "species"])
birds["density_class"] = pd.cut(
    birds["density"],
    bins=[0, 50, 500, float("inf")],
    labels=CLASS_ORDER,
    right=False,
)
birds["month_num"] = pd.to_numeric(birds["month"], errors="coerce")
birds = birds[birds["month_num"].isin(MONTH_NAMES)].copy()
birds["month_label"] = birds["month_num"].map(MONTH_NAMES)
if birds.empty:
    st.warning("No sightings match the selected species.")
    st.stop()
month_counts = (
    birds.groupby(["month_label", "density_class"], observed=True)
    .size()
    .reset_index(name="sightings")
)
species_options = birds["species"].value_counts().head(20).index.tolist()
species_counts = (
    birds[birds["species"].isin(species_options)]
    .groupby(["species", "density_class", "month_label"], observed=True)
    .size()
    .reset_index(name="sightings")
)
species_counts["label"] = species_counts["species"].map(sf.label)

with st.container(border=True):
    st.markdown("**Explore seasonality**")
    controls = st.container(horizontal=True, vertical_alignment="bottom")
    with controls:
        selected_classes = st.multiselect(
            "Area types",
            CLASS_ORDER,
            default=CLASS_ORDER,
            key="q3_area_types",
        )
        selected_species = st.multiselect(
            "Species in detail view",
            species_options,
            default=species_options[:6],
            format_func=sf.label,
            max_selections=10,
            key="q3_species_" + "|".join(selected),
        )
    st.caption(
        "Use the area-type filter for the overall comparison and choose up to 10 common species "
        "for the detailed heatmap."
        + (" The overall comparison is limited to your sidebar species selection." if selected else "")
    )

if not selected_classes:
    st.warning("Select at least one area type to display the comparison.")
    st.stop()

selected_months = month_counts[month_counts["density_class"].isin(selected_classes)].copy()
selected_months["share"] = selected_months["sightings"] / selected_months.groupby(
    "density_class", observed=True
)["sightings"].transform("sum")

wide = selected_months.pivot(index="month_label", columns="density_class", values="share")
if {"Urban", "Rural"}.issubset(wide.columns):
    gap_month = (wide["Urban"] - wide["Rural"]).abs().idxmax()
    chart_title = (
        f"{gap_month} shows the biggest urban-rural gap: "
        f"{wide.loc[gap_month, 'Urban']:.0%} urban vs {wide.loc[gap_month, 'Rural']:.0%} rural"
    )
else:
    chart_title = "Share of each area's sightings by observed month"

share_chart = (
    alt.Chart(selected_months)
    .mark_bar()
    .encode(
        x=alt.X("month_label:N", sort=MONTH_ORDER, axis=alt.Axis(labelAngle=0), title="Month"),
        xOffset=alt.XOffset("density_class:N", sort=CLASS_ORDER),
        y=alt.Y(
            "share:Q",
            axis=alt.Axis(format="%"),
            title="Share of the area type's sightings",
        ),
        color=alt.Color(
            "density_class:N",
            scale=alt.Scale(domain=CLASS_ORDER, range=CLASS_COLORS),
            sort=CLASS_ORDER,
            title="Area type",
        ),
        tooltip=[
            alt.Tooltip("month_label:N", title="Month"),
            alt.Tooltip("density_class:N", title="Area type"),
            alt.Tooltip("share:Q", title="Share", format=".1%"),
            alt.Tooltip("sightings:Q", title="Sightings", format=","),
        ],
    )
    .properties(
        title=alt.TitleParams(
            text=chart_title,
            subtitle="Shares are normalized within each area type so different report totals are comparable",
        ),
        height=380,
    )
)
st.altair_chart(
    share_chart,
    width="stretch",
    alt="Share of rural, suburban, and urban bird sightings reported in each observed month",
)
st.caption(
    "Monthly shares are calculated separately within each area type. Hover for the share and raw "
    "count, or use the area-type selector to focus the comparison."
)

if selected_species:
    detailed = species_counts[
        species_counts["species"].isin(selected_species)
        & species_counts["density_class"].isin(selected_classes)
    ].copy()
    detailed["share"] = detailed["sightings"] / detailed.groupby(
        ["species", "density_class"], observed=True
    )["sightings"].transform("sum")

    heatmap = (
        alt.Chart(detailed)
        .mark_rect()
        .encode(
            x=alt.X("month_label:N", sort=MONTH_ORDER, title="Month"),
            y=alt.Y("label:N", title="Species", axis=alt.Axis(labelLimit=320)),
            color=alt.Color(
                "share:Q",
                scale=alt.Scale(scheme="viridis"),
                title="Share of species sightings",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Species"),
                alt.Tooltip("density_class:N", title="Area type"),
                alt.Tooltip("month_label:N", title="Month"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
                alt.Tooltip("sightings:Q", title="Sightings", format=","),
            ],
        )
        .properties(width=190, height=alt.Step(28))
        .facet(
            column=alt.Column("density_class:N", sort=CLASS_ORDER, title="Area type")
        )
        .properties(title="Monthly timing of selected species by area type")
    )
    st.altair_chart(
        heatmap,
        alt="Monthly distribution of selected species sightings across population-density groups",
    )
    st.caption(
        "Within each species and area type, color represents the share reported in each available "
        "month. Hover for exact values and change the species selector to compare different birds."
    )
else:
    detailed = species_counts.iloc[0:0].copy()
    st.info("Select at least one species to display the detailed timing heatmap.")

st.write(
    "Rural and suburban reporting is weighted more toward January, while urban reporting shifts "
    "toward May; October contributes the smallest share in every area type. Some individual "
    "species show the same shift, but the three-month sample cannot describe the full seasonal "
    "cycle, and reporting behavior may account for part of the difference."
)

with st.expander("View the underlying data"):
    st.markdown("**Monthly area-type data**")
    st.dataframe(
        selected_months.sort_values(["density_class", "month_label"]),
        hide_index=True,
        alt="Monthly sighting shares and counts by area type",
    )
    if not detailed.empty:
        st.markdown("**Selected-species data**")
        st.dataframe(
            detailed.sort_values(["species", "density_class", "month_label"]),
            hide_index=True,
            alt="Monthly sighting shares and counts for the selected species",
        )

st.caption(
    "Source: eBird (Cornell Lab of Ornithology) via GBIF.org, CC BY 4.0, "
    "January, May, and October 2024 · ZIP data: SimpleMaps US ZIP Codes Database. "
    "Bird locations were matched to ZIP centroids using rounded latitude/longitude grid cells."
)
