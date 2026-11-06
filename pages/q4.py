import streamlit as st
import pandas as pd
import altair as alt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_filter as sf

selected = sf.species_sidebar()

st.title("Texas Bird Explorer")
st.markdown(
    "#### Are certain species reported disproportionately more in specific counties or timezones?"
)

COMMON_NAMES = {
    "Agelaius phoeniceus": "Red-winged Blackbird",
    "Ardea alba": "Great Egret",
    "Ardea herodias": "Great Blue Heron",
    "Cardinalis cardinalis": "Northern Cardinal",
    "Cathartes aura": "Turkey Vulture",
    "Coragyps atratus": "Black Vulture",
    "Corthylio calendula": "Ruby-crowned Kinglet",
    "Corvus brachyrhynchos": "American Crow",
    "Cyanocitta cristata": "Blue Jay",
    "Haemorhous mexicanus": "House Finch",
    "Melanerpes carolinus": "Red-bellied Woodpecker",
    "Mimus polyglottos": "Northern Mockingbird",
    "Passer domesticus": "House Sparrow",
    "Poecile carolinensis": "Carolina Chickadee",
    "Quiscalus mexicanus": "Great-tailed Grackle",
    "Sayornis phoebe": "Eastern Phoebe",
    "Sturnus vulgaris": "European Starling",
    "Thryothorus ludovicianus": "Carolina Wren",
    "Zenaida asiatica": "White-winged Dove",
    "Zenaida macroura": "Mourning Dove",
}


def label(species):
    return sf.label(species)  # shared, larger common-name table


# Load and summarize in one cached step, so only the small summary table
# stays in memory instead of the ~2M raw sightings.
@st.cache_data(show_spinner="Loading bird sightings...")
def county_lift(n_counties=10, n_species=20, only=()):
    birds = pd.read_parquet(
        'gs://cs329e-fall2026rocketlabs/processed/birddb_enriched.parquet',
        columns=["species", "county_name", "timezone", "zip_count"],
    )
    # Only sightings that matched a ZIP grid cell have a county/timezone
    birds = birds.dropna(subset=["zip_count"])

    top_counties = birds["county_name"].value_counts().head(n_counties).index.tolist()
    # `only` = species chosen in the sidebar; otherwise the most common statewide
    top_species = (
        list(only) if only else birds["species"].value_counts().head(n_species).index.tolist()
    )

    # Each species' share of sightings statewide
    tx_share = birds["species"].value_counts(normalize=True)

    # Sightings per county/species, limited to the top counties
    in_top = birds[birds["county_name"].isin(top_counties)]
    heat = in_top.groupby(["county_name", "species"]).size().reset_index(name="sightings")

    # Each species' share of sightings within its county
    heat["county_share"] = heat["sightings"] / heat.groupby("county_name")["sightings"].transform("sum")

    # Lift = how many times more common in this county than statewide
    heat["lift"] = heat["county_share"] / heat["species"].map(tx_share)

    heat = heat[heat["species"].isin(top_species)].copy()
    heat["label"] = heat["species"].map(label)

    central = (birds["timezone"] == "America/Chicago").mean()
    return heat, top_counties, [label(s) for s in top_species], central


sf.banner(selected)
heat, top_counties, species_order, central_share = county_lift(only=tuple(selected))

if selected:
    chart_title = alt.TitleParams(
        text="Selected species by county, compared with statewide",
        subtitle="Red = more common than statewide, blue = less common, gray = no sightings",
    )
else:
    chart_title = alt.TitleParams(
        text=['Eastern birds like crows and blue jays cluster in North and East Texas',
              'but are absent from South Texas'],
        subtitle='Red = more common than statewide, blue = less common, gray = no sightings'
    )

chart = alt.Chart(heat).mark_rect().encode(
    alt.X('county_name:N', sort=top_counties, title='County (most sightings → fewest)'),
    alt.Y('label:N', sort=species_order, title='Species (most common statewide → least)',
          axis=alt.Axis(labelOverlap=False, labelLimit=320)),
    alt.Color('lift:Q', title=['Times as common', 'as statewide'],
              legend=alt.Legend(format='.2~f'),
              scale=alt.Scale(type='log', domainMid=1, scheme='redblue', reverse=True)),
    tooltip=[alt.Tooltip('county_name:N', title='County'),
             alt.Tooltip('label:N', title='Species'),
             alt.Tooltip('sightings:Q', format=','),
             alt.Tooltip('lift:Q', title='Times as common as statewide', format='.2f')]
).properties(
    title=chart_title,
    height=alt.Step(24)
).configure_view(fill='#d9d9d9')  # gray marks county/species pairs with no sightings

st.altair_chart(chart, width='stretch')

if selected:
    st.markdown("##### Where the selected species are reported")
    sf.species_map(selected)

st.write(
    "Raw sighting counts mostly show where the most birders are, so each cell is colored by "
    "how much more (or less) common a species is in that county than statewide. With that "
    "adjustment, a clear regional split shows up. Eastern birds like American Crows, Blue Jays "
    "and Red-bellied Woodpeckers are about 2x as common in Dallas, Tarrant and Harris, but do "
    "not appear at all in South Texas counties like Cameron and Hidalgo. South Texas leans "
    "toward birds like Great-tailed Grackles instead, and the coastal counties have more "
    "herons and egrets."
)
st.write(
    f"Timezone was not very useful: {central_share:.1%} of matched sightings are in Central "
    "Time, with only the El Paso region in Mountain Time."
)

with st.expander("View the underlying data"):
    st.dataframe(
        heat[["county_name", "label", "sightings", "county_share", "lift"]]
        .sort_values("lift", ascending=False),
        width='stretch', hide_index=True,
    )

st.caption("Source: eBird (Cornell Lab of Ornithology) via GBIF.org, CC BY 4.0, Jan, May and Oct 2024 "
           "· ZIP data: SimpleMaps US ZIP Codes Database.")
