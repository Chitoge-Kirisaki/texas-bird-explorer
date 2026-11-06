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
    "#### Which species show the smallest geographic spread across Texas in 2024? "
    "What does this finding imply?"
)

COMMON_NAMES = {
    "Amazona viridigenalis": "Red-crowned Parrot",
    "Aphelocoma wollweberi": "Mexican Jay",
    "Aramus guarauna": "Limpkin",
    "Charadrius melodus": "Piping Plover",
    "Falco femoralis": "Aplomado Falcon",
    "Fregata magnificens": "Magnificent Frigatebird",
    "Grus americana": "Whooping Crane",
    "Haematopus palliatus": "American Oystercatcher",
    "Icterus gularis": "Altamira Oriole",
    "Lonchura punctulata": "Scaly-breasted Munia",
    "Melanerpes formicivorus": "Acorn Woodpecker",
    "Myiarchus tuberculifer": "Dusky-capped Flycatcher",
    "Ortalis vetula": "Plain Chachalaca",
    "Psittacara holochlorus": "Green Parakeet",
    "Rupornis magnirostris": "Roadside Hawk",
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
    spread["label"] = spread["species"].map(label)
    return spread, total_cells


# Without a minimum, the list is just species seen once, so we only keep
# species with enough sightings to say something about their range.
MIN_SIGHTINGS = 500

spread, total_cells = species_spread()

sf.banner(selected)
spread["highlight"] = spread["species"].isin(selected)
common = spread[spread["sightings"] >= MIN_SIGHTINGS]

narrow = common.nsmallest(15, "grid_cells").copy()
if selected:
    # Always show the selected species, even below the sightings minimum or outside the 15.
    narrow = pd.concat([narrow, spread[spread["highlight"] & ~spread["species"].isin(narrow["species"])]])
    below = spread[spread["highlight"] & (spread["sightings"] < MIN_SIGHTINGS)]["label"].tolist()
    if below:
        st.caption(
            f"Shown for reference although under {MIN_SIGHTINGS} sightings (range estimate is "
            "less reliable): " + ", ".join(below)
        )
narrow["bar_label"] = (narrow["grid_cells"].astype(str) + " cells ("
                       + narrow["sightings"].map("{:,}".format) + " sightings)")

base = alt.Chart(narrow).encode(
    alt.X('grid_cells:Q', title='Grid cells where observed',
          scale=alt.Scale(domain=[0, narrow["grid_cells"].max() * 1.45])),  # room for labels
    alt.Y('label:N', sort='x', title='Species',
          axis=alt.Axis(labelOverlap=False, labelLimit=320)),
)
bars = base.mark_bar().encode(
    color=alt.condition("datum.highlight", alt.value("#f97316"), alt.value("steelblue")),
    tooltip=[alt.Tooltip('label:N', title='Species'),
             alt.Tooltip('grid_cells:Q', title='Grid cells'),
             alt.Tooltip('sightings:Q', format=',')]
)
labels = base.mark_text(align='left', dx=3).encode(text='bar_label:N')

if selected:
    chart_title = alt.TitleParams(
        text='Selected species (orange) compared with the 15 most range-restricted birds',
        subtitle=f'Grid cells where each species was observed, out of {total_cells:,} grid cells statewide'
    )
else:
    chart_title = alt.TitleParams(
        text=["Texas's most range-restricted birds live in the Rio Grande Valley,",
              "along the coast, and in West Texas mountains"],
        subtitle=f'Species with at least {MIN_SIGHTINGS} sightings, out of {total_cells:,} grid cells statewide'
    )
final = (bars + labels).properties(title=chart_title, height=alt.Step(26))

st.altair_chart(final, width='stretch')

if selected:
    st.markdown("##### Where the selected species are reported")
    sf.species_map(selected)

st.write(
    f"Only the {len(common)} species with at least {MIN_SIGHTINGS} sightings are included, so "
    "one-off sightings don't dominate the chart. The birds with the smallest spread are not rare "
    "in the data: many are reported hundreds or thousands of times, but only in a few places. "
    "They are tied to specific habitats: the Rio Grande Valley (Plain Chachalaca, Altamira "
    "Oriole), the coast (Whooping Crane, Piping Plover), and the West Texas mountains (Mexican Jay)."
)
st.markdown(
    "**What this implies:** a few small areas are home to birds found nowhere else in Texas, and "
    "several of these species are endangered or threatened, so protecting those areas matters. "
    "A couple, like the Roadside Hawk, are rare visitors that many birders went to see in one "
    "spot, which shows that sighting counts reflect birder attention, not just how many birds "
    "are out there."
)

with st.expander("View the underlying data"):
    st.dataframe(
        common.sort_values("grid_cells")[["label", "grid_cells", "sightings"]],
        width='stretch', hide_index=True,
    )

st.caption("Source: eBird (Cornell Lab of Ornithology) via GBIF.org, CC BY 4.0, Jan, May and Oct 2024 "
           "· ZIP data: SimpleMaps US ZIP Codes Database.")
