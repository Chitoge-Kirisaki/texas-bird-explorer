import streamlit as st
import pandas as pd
import altair as alt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_filter as sf

selected = sf.species_sidebar()

st.title("Texas Bird Explorer")
st.markdown("#### Which species show the widest geographic spread across Texas in 2024?")

COMMON_NAMES = {
    "Agelaius phoeniceus": "Red-winged Blackbird",
    "Ardea alba": "Great Egret",
    "Ardea herodias": "Great Blue Heron",
    "Baeolophus atricristatus": "Black-crested Titmouse",
    "Bubulcus ibis": "Cattle Egret",
    "Buteo jamaicensis": "Red-tailed Hawk",
    "Buteo lineatus": "Red-shouldered Hawk",
    "Caracara plancus": "Crested Caracara",
    "Cardinalis cardinalis": "Northern Cardinal",
    "Cathartes aura": "Turkey Vulture",
    "Charadrius vociferus": "Killdeer",
    "Columba livia": "Rock Pigeon",
    "Coragyps atratus": "Black Vulture",
    "Corthylio calendula": "Ruby-crowned Kinglet",
    "Dryobates scalaris": "Ladder-backed Woodpecker",
    "Falco sparverius": "American Kestrel",
    "Haemorhous mexicanus": "House Finch",
    "Lanius ludovicianus": "Loggerhead Shrike",
    "Melanerpes aurifrons": "Golden-fronted Woodpecker",
    "Mimus polyglottos": "Northern Mockingbird",
    "Passer domesticus": "House Sparrow",
    "Quiscalus mexicanus": "Great-tailed Grackle",
    "Sayornis phoebe": "Eastern Phoebe",
    "Setophaga coronata": "Yellow-rumped Warbler",
    "Sialia sialis": "Eastern Bluebird",
    "Streptopelia decaocto": "Eurasian Collared-Dove",
    "Sturnella magna": "Eastern Meadowlark",
    "Sturnus vulgaris": "European Starling",
    "Tyrannus forficatus": "Scissor-tailed Flycatcher",
    "Zenaida asiatica": "White-winged Dove",
    "Zenaida macroura": "Mourning Dove",
}


def label(species):
    return sf.label(species)  # shared, larger common-name table


# Load and summarize in one cached step, so only the small summary table
# stays in memory instead of the ~2M raw sightings.
@st.cache_data(show_spinner="Loading bird sightings...")
def species_spread():
    birds = pd.read_parquet(
        'gs://cs329e-fall2026rocketlabs/processed/birddb_enriched.parquet',
        columns=["species", "grid_lat", "grid_lng"],
    ).dropna(subset=["grid_lat", "grid_lng"])

    # Count sightings per species, then the distinct grid cells each appears in
    sightings = birds.groupby("species").size().rename("sightings")
    cells = birds.drop_duplicates()
    grid_cells = cells.groupby("species").size().rename("grid_cells")

    spread = pd.concat([sightings, grid_cells], axis=1).reset_index()
    total_cells = len(cells[["grid_lat", "grid_lng"]].drop_duplicates())
    spread["pct_cells"] = spread["grid_cells"] / total_cells   # share of Texas cells with any sighting
    spread["label"] = spread["species"].map(label)
    return spread, total_cells


spread, total_cells = species_spread()

sf.banner(selected)
spread["highlight"] = spread["species"].isin(selected)

top_spread = spread.nlargest(15, "grid_cells").copy()
if selected:
    # Always show the selected species, even if they are outside the top 15.
    top_spread = pd.concat([top_spread, spread[spread["highlight"] & ~spread["species"].isin(top_spread["species"])]])
top_spread["pct_label"] = (top_spread["pct_cells"] * 100).round(0).astype(int).astype(str) + "%"

base = alt.Chart(top_spread).encode(
    alt.X('pct_cells:Q', axis=alt.Axis(format='%'), title='Share of Texas grid cells where observed'),
    alt.Y('label:N', sort='-x', title='Species',
          axis=alt.Axis(labelOverlap=False, labelLimit=320)),
)
bars = base.mark_bar().encode(
    color=alt.condition("datum.highlight", alt.value("#f97316"), alt.value("steelblue")),
    tooltip=[alt.Tooltip('label:N', title='Species'),
             alt.Tooltip('grid_cells:Q', title='Grid cells'),
             alt.Tooltip('sightings:Q', format=','),
             alt.Tooltip('pct_cells:Q', title='Share of cells', format='.0%')]
)
labels = base.mark_text(align='left', dx=3).encode(text='pct_label:N')

if selected:
    chart_title = alt.TitleParams(
        text='Selected species (orange) compared with the 15 most widespread birds',
        subtitle=f'Share of the {total_cells:,} Texas grid cells where each species was observed'
    )
else:
    chart_title = alt.TitleParams(
        text=['Mourning Doves and Turkey Vultures are the most widespread birds,',
              'seen in over 60% of Texas grid cells'],
        subtitle=f'Top 15 species by number of grid cells observed, out of {total_cells:,} grid cells statewide'
    )
final = (bars + labels).properties(title=chart_title, height=alt.Step(26))

st.altair_chart(final, width='stretch')

if selected:
    st.markdown("##### Where the selected species are reported")
    sf.species_map(selected)

st.write(
    "The most widespread birds in Texas are the Mourning Dove and Turkey Vulture. Hawks like "
    "the Red-tailed Hawk and American Kestrel are seen in almost as many places, even though "
    "they are reported far less often. The most-reported bird, the Northern Cardinal, ranks only "
    "fourth, which shows that being seen often is not the same as being seen everywhere."
)

st.markdown("##### Being reported often is not the same as being widespread")

scatter = alt.Chart(spread).mark_circle(opacity=0.5).encode(
    alt.X('sightings:Q', scale=alt.Scale(type='log'), title='Total sightings (log scale)'),
    alt.Y('grid_cells:Q', title='Grid cells where observed'),
    color=alt.condition("datum.highlight", alt.value("#f97316"), alt.value("steelblue")),
    size=alt.condition("datum.highlight", alt.value(200), alt.value(40)),
    opacity=alt.condition("datum.highlight", alt.value(1.0), alt.value(0.4)),
    tooltip=[alt.Tooltip('label:N', title='Species'),
             alt.Tooltip('sightings:Q', format=','),
             alt.Tooltip('grid_cells:Q', title='Grid cells')]
).properties(
    title=alt.TitleParams(
        text='Geographic spread vs. number of sightings',
        subtitle='Each dot is a species' + ('; orange = your selection' if selected else '')
    ),
    height=380
)

st.altair_chart(scatter, width='stretch')

with st.expander("View the underlying data"):
    st.dataframe(
        spread.sort_values("grid_cells", ascending=False)
        [["label", "grid_cells", "sightings", "pct_cells"]],
        width='stretch', hide_index=True,
    )

st.caption("Source: eBird (Cornell Lab of Ornithology) via GBIF.org, CC BY 4.0, Jan, May and Oct 2024 "
           "· ZIP data: SimpleMaps US ZIP Codes Database.")
