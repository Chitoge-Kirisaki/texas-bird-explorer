import altair as alt
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_filter as sf

selected = sf.species_sidebar()

st.title("Texas Bird Explorer")
st.markdown(
    "#### Which Texas regions or ZIP codes report the highest bird species diversity, "
    "and does this correlate with population density?"
)
st.write(
    "Diversity is the number of distinct species reported in an area. Because the bird and ZIP "
    "datasets were joined on a rounded coordinate grid, the smallest areas below are grid cells "
    "containing one or more ZIP centroids rather than exact ZIP boundaries."
)

sf.banner(selected)

# Load the processed datasets directly on this page.
zip_summary = pd.read_parquet(
    "gs://cs329e-fall2026rocketlabs/processed/zip_summary.parquet"
)
birds = pd.read_parquet(
    "gs://cs329e-fall2026rocketlabs/processed/birddb_enriched.parquet",
    columns=["species", "county_name", "zip_count", "density"],
).dropna(subset=["zip_count", "county_name"])
county_diversity = (
    birds.groupby("county_name")
    .agg(
        species_diversity=("species", "nunique"),
        sightings=("species", "size"),
        median_density=("density", "median"),
    )
    .reset_index()
)

valid_cells = zip_summary.dropna(
    subset=["density", "species_diversity", "total_sightings"]
)
valid_cells = valid_cells[(valid_cells["density"] > 0) & (valid_cells["total_sightings"] > 0)]

with st.container(border=True):
    st.markdown("**Explore reporting effort**")
    controls = st.container(horizontal=True, vertical_alignment="bottom")
    threshold_options = [1, 10, 25, 50, 100, 250, 500]
    with controls:
        minimum_sightings = st.select_slider(
            "Minimum sightings per grid cell",
            options=threshold_options,
            value=threshold_options[0],
            key="q1_minimum_sightings",
        )
        county_count = st.slider(
            "Counties in ranking", 5, 20, 15, key="q1_county_count"
        )
    st.caption(
        "Raise the sighting threshold to compare places with more similar reporting effort. "
        "The threshold filters the density scatter plot; the county ranking uses all county sightings."
    )

cells = valid_cells[valid_cells["total_sightings"] >= minimum_sightings].copy()
if cells.empty:
    st.warning("No grid cells meet this reporting threshold.")
    st.stop()

top_counties = county_diversity.nlargest(county_count, "species_diversity")
county_chart = (
    alt.Chart(top_counties)
    .mark_bar(color="#3b82f6")
    .encode(
        x=alt.X("species_diversity:Q", title="Distinct species reported"),
        y=alt.Y("county_name:N", sort="-x", title="County"),
        tooltip=[
            alt.Tooltip("county_name:N", title="County"),
            alt.Tooltip("species_diversity:Q", title="Distinct species", format=","),
            alt.Tooltip("sightings:Q", title="Sightings", format=","),
            alt.Tooltip("median_density:Q", title="Median density", format=",.0f"),
        ],
    )
    .properties(height=alt.Step(24))
)
st.altair_chart(
    county_chart,
    width="stretch",
    alt="Texas counties ranked by the number of distinct bird species reported",
)
st.caption(
    "County-level ranking of reported species diversity. Hover over a bar for its sighting count "
    "and median population density; change the ranking size above to show more or fewer counties."
)

rho = cells["density"].rank().corr(cells["species_diversity"].rank())
highlight = None
if selected:
    # Grid cells where the selected species were reported, matched on the rounded grid key.
    sp = sf.species_rows(tuple(selected), ("species", "grid_lat", "grid_lng")).dropna()
    sp_cells = (
        sp.assign(grid_lat=sp["grid_lat"].round(1), grid_lng=sp["grid_lng"].round(1))
        .groupby(["grid_lat", "grid_lng"])
        .size()
        .reset_index(name="species_sightings")
    )
    keyed = cells.assign(
        grid_lat=cells["grid_lat"].round(1), grid_lng=cells["grid_lng"].round(1)
    )
    highlight = keyed.merge(sp_cells, on=["grid_lat", "grid_lng"])

points = (
    alt.Chart(cells)
    .mark_circle(opacity=0.65 if highlight is None else 0.2, size=48)
    .encode(
        x=alt.X(
            "density:Q",
            scale=alt.Scale(type="log"),
            title="Population density (people per sq km, log scale)",
        ),
        y=alt.Y("species_diversity:Q", title="Distinct species reported"),
        color=alt.Color(
            "total_sightings:Q",
            scale=alt.Scale(type="log", scheme="viridis"),
            title="Sightings (log)",
        ),
        tooltip=[
            alt.Tooltip("county_name:N", title="County"),
            alt.Tooltip("density:Q", title="People per sq km", format=",.0f"),
            alt.Tooltip("species_diversity:Q", title="Distinct species", format=","),
            alt.Tooltip("total_sightings:Q", title="Sightings", format=","),
        ],
    )
)
trend = (
    alt.Chart(cells)
    .transform_regression("density", "species_diversity", method="log")
    .mark_line(color="black", strokeDash=[6, 3], clip=True)
    .encode(
        x=alt.X("density:Q", scale=alt.Scale(type="log")),
        y=alt.Y("species_diversity:Q"),
    )
)
layers = points + trend
subtitle = "Dashed line is a log-linear trend; point color represents reporting effort"
if highlight is not None and not highlight.empty:
    marked = (
        alt.Chart(highlight)
        .mark_circle(color="#f97316", stroke="black", strokeWidth=0.6, opacity=0.9, size=90)
        .encode(
            x=alt.X("density:Q", scale=alt.Scale(type="log")),
            y=alt.Y("species_diversity:Q"),
            tooltip=[
                alt.Tooltip("county_name:N", title="County"),
                alt.Tooltip("density:Q", title="People per sq km", format=",.0f"),
                alt.Tooltip("species_diversity:Q", title="Distinct species", format=","),
                alt.Tooltip("species_sightings:Q", title="Selected-species sightings", format=","),
            ],
        )
    )
    layers = points + trend + marked
    subtitle = (
        f"Orange = the {len(highlight):,} grid cells where the selected species were reported; "
        "gray-faded = all other cells"
    )
density_chart = layers.properties(
    title=alt.TitleParams(
        text=f"Species diversity and population density: Spearman correlation = {rho:.2f}",
        subtitle=subtitle,
    ),
    height=400,
)
st.altair_chart(
    density_chart,
    width="stretch",
    alt="Relationship between population density, reported species diversity, and sighting effort",
)
st.caption(
    "Grid-cell diversity versus population density. Hover to inspect a cell; point color shows "
    "how many sightings contribute to its diversity count, and the filter changes the included cells."
)

if highlight is not None:
    if highlight.empty:
        st.warning("The selected species were not reported in any grid cell passing the filter above.")
    else:
        st.caption(
            f"Selected species appear in cells with a median of {highlight['species_diversity'].median():.0f} "
            f"species and median density {highlight['density'].median():,.0f} people per sq km, versus "
            f"{cells['species_diversity'].median():.0f} species and {cells['density'].median():,.0f} "
            "for all cells shown."
        )
        st.markdown("##### Where the selected species are reported")
        sf.species_map(selected)

st.write(
    "The most diverse counties combine major population centers with bird-rich coastal and border "
    "habitats. The full dataset shows a moderate positive relationship between density and reported "
    "diversity. Point colors also show that many diverse cells have more sightings. This comparison "
    "reflects both habitat and reporting effort, so it cannot establish that population density "
    "causes higher bird diversity."
)

with st.expander("View the underlying data"):
    st.markdown("**County ranking data**")
    st.dataframe(
        top_counties.sort_values("species_diversity", ascending=False),
        hide_index=True,
        alt="County species-diversity ranking data",
    )
    st.markdown("**Filtered grid-cell data**")
    st.dataframe(
        cells[
            [
                "county_name",
                "grid_lat",
                "grid_lng",
                "density",
                "species_diversity",
                "total_sightings",
            ]
        ].sort_values("species_diversity", ascending=False),
        hide_index=True,
        alt="Filtered grid-cell data used in the diversity charts",
    )

st.caption(
    "Source: eBird (Cornell Lab of Ornithology) via GBIF.org, CC BY 4.0, "
    "January, May, and October 2024 · ZIP data: SimpleMaps US ZIP Codes Database. "
    "Bird locations were matched to ZIP centroids using rounded latitude/longitude grid cells."
)
