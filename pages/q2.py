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


st.title("Texas Bird Explorer")
st.markdown(
    "#### Do more densely populated ZIP codes see fewer individuals reported per species than rural ones?"
)
st.write(
    "An observation record represents one species on one checklist, so this page compares the "
    "reported individual count per sighting. Records without a count were filled with 1 during "
    "data preparation, which pulls averages down slightly across all groups."
)

sf.banner(selected)

# Load the processed datasets directly on this page.
zip_summary = pd.read_parquet(
    "gs://cs329e-fall2026rocketlabs/processed/zip_summary.parquet"
)
zip_summary["density_class"] = pd.cut(
    zip_summary["density"],
    bins=[0, 50, 500, float("inf")],
    labels=CLASS_ORDER,
    right=False,
)
bird_columns = ["individualCount", "density", "zip_count"]
if selected:
    bird_columns += ["species", "grid_lat", "grid_lng", "county_name"]
    birds = sf.species_rows(tuple(selected), tuple(bird_columns))
else:
    birds = pd.read_parquet(
        "gs://cs329e-fall2026rocketlabs/processed/birddb_enriched.parquet",
        columns=bird_columns,
    )
birds = birds.dropna(subset=["zip_count", "density", "individualCount"])
birds["density_class"] = pd.cut(
    birds["density"],
    bins=[0, 50, 500, float("inf")],
    labels=CLASS_ORDER,
    right=False,
)
count_stats = (
    birds.groupby("density_class", observed=True)["individualCount"]
    .agg(mean="mean", median="median", sightings="size")
    .reset_index()
)

if selected:
    # Rebuild the grid-cell table from only the selected species' sightings.
    cells = (
        birds.groupby(["grid_lat", "grid_lng"])
        .agg(
            avg_individual_count=("individualCount", "mean"),
            total_sightings=("individualCount", "size"),
            density=("density", "mean"),
            county_name=("county_name", "first"),
        )
        .reset_index()
    )
    cells["density_class"] = pd.cut(
        cells["density"], bins=[0, 50, 500, float("inf")], labels=CLASS_ORDER, right=False
    )
else:
    cells = zip_summary
cells = cells.dropna(
    subset=["density", "avg_individual_count", "total_sightings", "county_name"]
)
cells = cells[(cells["density"] > 0) & (cells["avg_individual_count"] > 0)]
if selected:
    st.caption(
        "Grid-cell averages and the all-sighting summary below are recomputed from the selected "
        "species only."
    )

with st.container(border=True):
    st.markdown("**Choose comparable grid cells**")
    controls = st.container(horizontal=True, vertical_alignment="bottom")
    threshold_options = [1, 10, 25, 50, 100, 250, 500]
    with controls:
        selected_classes = st.multiselect(
            "Area types",
            CLASS_ORDER,
            default=CLASS_ORDER,
            key="q2_area_types",
        )
        minimum_sightings = st.select_slider(
            "Minimum sightings per grid cell",
            options=threshold_options,
            value=threshold_options[0],
            key="q2_minimum_sightings",
        )
    st.caption(
        "Select area types and raise the threshold to see whether the distribution changes when "
        "low-reporting grid cells are excluded."
    )

if not selected_classes:
    st.warning("Select at least one area type to display the comparison.")
    st.stop()

filtered = cells[
    cells["density_class"].isin(selected_classes)
    & (cells["total_sightings"] >= minimum_sightings)
].copy()
if filtered.empty:
    st.warning("No grid cells meet the selected filters.")
    st.stop()

median_cells = (
    filtered.groupby("density_class", observed=True)["avg_individual_count"]
    .median()
    .reindex(selected_classes)
    .dropna()
    .reset_index()
)
median_cells["label"] = median_cells["avg_individual_count"].map(lambda value: f"{value:.1f}")
median_title = ", ".join(
    f"{row.density_class.lower()} {row.avg_individual_count:.1f}"
    for row in median_cells.itertuples()
)

box = (
    alt.Chart(filtered)
    .mark_boxplot(size=55)
    .encode(
        x=alt.X(
            "density_class:N",
            scale=alt.Scale(domain=CLASS_ORDER),
            axis=alt.Axis(labelAngle=0),
            title="Area type",
        ),
        y=alt.Y(
            "avg_individual_count:Q",
            scale=alt.Scale(type="log"),
            title="Average individuals per sighting (log scale)",
        ),
        color=alt.Color(
            "density_class:N",
            scale=alt.Scale(domain=CLASS_ORDER, range=CLASS_COLORS),
            legend=None,
        ),
    )
)
labels = (
    alt.Chart(median_cells)
    .mark_text(dx=40, align="left", fontWeight="bold")
    .encode(
        x=alt.X("density_class:N", scale=alt.Scale(domain=CLASS_ORDER)),
        y=alt.Y("avg_individual_count:Q", scale=alt.Scale(type="log")),
        text=alt.Text("label:N"),
    )
)
box_chart = (box + labels).properties(
    title=alt.TitleParams(
        text=f"Median birds per sighting: {median_title}",
        subtitle="Each box summarizes grid-cell averages; the number beside it is the median",
    ),
    height=400,
)
st.altair_chart(
    box_chart,
    width="stretch",
    alt="Distribution of average individuals per bird sighting across population-density groups",
)
st.caption(
    "Each box summarizes grid-cell averages on a log scale. Hover over the box plot for its "
    "distribution and use the filters to compare density groups or reporting thresholds."
)

scatter = (
    alt.Chart(filtered)
    .mark_circle(opacity=0.55, size=48)
    .encode(
        x=alt.X(
            "density:Q",
            scale=alt.Scale(type="log"),
            title="Population density (people per sq km, log scale)",
        ),
        y=alt.Y(
            "avg_individual_count:Q",
            scale=alt.Scale(type="log"),
            title="Average individuals per sighting (log scale)",
        ),
        color=alt.Color(
            "density_class:N",
            scale=alt.Scale(domain=CLASS_ORDER, range=CLASS_COLORS),
            sort=CLASS_ORDER,
            title="Area type",
        ),
        tooltip=[
            alt.Tooltip("county_name:N", title="County"),
            alt.Tooltip("density_class:N", title="Area type"),
            alt.Tooltip("density:Q", title="People per sq km", format=",.0f"),
            alt.Tooltip(
                "avg_individual_count:Q", title="Average individuals", format=",.2f"
            ),
            alt.Tooltip("total_sightings:Q", title="Sightings", format=","),
        ],
    )
    .properties(height=380)
)
st.altair_chart(
    scatter,
    width="stretch",
    alt="Average individuals per sighting compared with population density in each grid cell",
)
st.caption(
    "Each point is a grid cell. Hover for its county, average count, density, and reporting volume; "
    "the controls above filter the points shown."
)

selected_stats = count_stats[count_stats["density_class"].isin(selected_classes)].copy()
long_stats = selected_stats.melt(
    id_vars=["density_class", "sightings"],
    value_vars=["mean", "median"],
    var_name="statistic",
    value_name="individuals_per_sighting",
)
comparison = (
    alt.Chart(long_stats)
    .mark_bar()
    .encode(
        x=alt.X("density_class:N", sort=CLASS_ORDER, title="Area type"),
        xOffset=alt.XOffset("statistic:N", sort=["median", "mean"]),
        y=alt.Y("individuals_per_sighting:Q", title="Individuals per sighting"),
        color=alt.Color(
            "statistic:N",
            scale=alt.Scale(domain=["median", "mean"], range=["#3b82f6", "#94a3b8"]),
            title="Statistic",
        ),
        tooltip=[
            alt.Tooltip("density_class:N", title="Area type"),
            alt.Tooltip("statistic:N", title="Statistic"),
            alt.Tooltip(
                "individuals_per_sighting:Q", title="Individuals per sighting", format=",.2f"
            ),
            alt.Tooltip("sightings:Q", title="Sighting records", format=","),
        ],
    )
    .properties(height=360)
)
st.altair_chart(
    comparison,
    width="stretch",
    alt="Mean and median individual counts per sighting for each population-density group",
)
st.caption(
    "Mean and median counts use every matched sighting record. Hover for exact values; a large "
    "mean-median gap indicates that a small number of large flocks affect the average."
)

st.write(
    "Typical grid cells do not show fewer birds per sighting as population density rises; the "
    "median increases slightly from rural to suburban and urban cells. Means are much less stable "
    "than medians because a small number of very large flock observations can dominate them, so "
    "the distribution and median are the more useful comparison."
)

with st.expander("View the underlying data"):
    st.markdown("**Filtered grid-cell averages**")
    st.dataframe(
        filtered[
            [
                "county_name",
                "density_class",
                "density",
                "avg_individual_count",
                "total_sightings",
            ]
        ].sort_values("avg_individual_count", ascending=False),
        hide_index=True,
        alt="Filtered grid-cell averages used in the Question 2 charts",
    )
    st.markdown("**All-sighting summary**")
    st.dataframe(
        selected_stats,
        hide_index=True,
        alt="Mean and median individual-count summary by area type",
    )

st.caption(
    "Source: eBird (Cornell Lab of Ornithology) via GBIF.org, CC BY 4.0, "
    "January, May, and October 2024 · ZIP data: SimpleMaps US ZIP Codes Database. "
    "Bird locations were matched to ZIP centroids using rounded latitude/longitude grid cells."
)
