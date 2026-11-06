"""Global species search shared by every Texas Bird Explorer question page.

The selection lives in st.session_state["species_sel"], so it follows the user
from page to page. Each page calls species_sidebar() once and then uses the
returned list of scientific names to filter or highlight its charts.
"""

import altair as alt
import pandas as pd
import streamlit as st

BIRDS_PATH = "gs://cs329e-fall2026rocketlabs/processed/birddb_enriched.parquet"

COMMON_NAMES = {
    "Agelaius phoeniceus": "Red-winged Blackbird",
    "Amazona viridigenalis": "Red-crowned Parrot",
    "Aphelocoma wollweberi": "Mexican Jay",
    "Aramus guarauna": "Limpkin",
    "Ardea alba": "Great Egret",
    "Ardea herodias": "Great Blue Heron",
    "Baeolophus atricristatus": "Black-crested Titmouse",
    "Bubulcus ibis": "Cattle Egret",
    "Buteo jamaicensis": "Red-tailed Hawk",
    "Buteo lineatus": "Red-shouldered Hawk",
    "Caracara plancus": "Crested Caracara",
    "Cardinalis cardinalis": "Northern Cardinal",
    "Cathartes aura": "Turkey Vulture",
    "Charadrius melodus": "Piping Plover",
    "Charadrius vociferus": "Killdeer",
    "Columba livia": "Rock Pigeon",
    "Coragyps atratus": "Black Vulture",
    "Corthylio calendula": "Ruby-crowned Kinglet",
    "Corvus brachyrhynchos": "American Crow",
    "Cyanocitta cristata": "Blue Jay",
    "Dryobates scalaris": "Ladder-backed Woodpecker",
    "Falco femoralis": "Aplomado Falcon",
    "Falco sparverius": "American Kestrel",
    "Fregata magnificens": "Magnificent Frigatebird",
    "Grus americana": "Whooping Crane",
    "Haematopus palliatus": "American Oystercatcher",
    "Haemorhous mexicanus": "House Finch",
    "Icterus gularis": "Altamira Oriole",
    "Lanius ludovicianus": "Loggerhead Shrike",
    "Lonchura punctulata": "Scaly-breasted Munia",
    "Melanerpes aurifrons": "Golden-fronted Woodpecker",
    "Melanerpes carolinus": "Red-bellied Woodpecker",
    "Melanerpes formicivorus": "Acorn Woodpecker",
    "Mimus polyglottos": "Northern Mockingbird",
    "Myiarchus tuberculifer": "Dusky-capped Flycatcher",
    "Ortalis vetula": "Plain Chachalaca",
    "Passer domesticus": "House Sparrow",
    "Poecile carolinensis": "Carolina Chickadee",
    "Psittacara holochlorus": "Green Parakeet",
    "Quiscalus mexicanus": "Great-tailed Grackle",
    "Rupornis magnirostris": "Roadside Hawk",
    "Sayornis phoebe": "Eastern Phoebe",
    "Setophaga coronata": "Yellow-rumped Warbler",
    "Sialia sialis": "Eastern Bluebird",
    "Streptopelia decaocto": "Eurasian Collared-Dove",
    "Sturnella magna": "Eastern Meadowlark",
    "Sturnus vulgaris": "European Starling",
    "Thryothorus ludovicianus": "Carolina Wren",
    "Tyrannus forficatus": "Scissor-tailed Flycatcher",
    "Zenaida asiatica": "White-winged Dove",
    "Zenaida macroura": "Mourning Dove",
}


def label(species):
    """'Common name (Latin name)' when a common name is known, else the Latin name."""
    common = COMMON_NAMES.get(species)
    return f"{common} ({species})" if common else species


@st.cache_data(show_spinner=False)
def _species_by_sightings():
    counts = pd.read_parquet(BIRDS_PATH, columns=["species"])["species"].dropna().value_counts()
    return counts.index.tolist()


def species_sidebar():
    """Render the sidebar search box and return the selected scientific names."""
    options = _species_by_sightings()
    saved = [s for s in st.session_state.get("species_sel", []) if s in options]

    def _sync():
        st.session_state["species_sel"] = st.session_state["_species_widget"]

    with st.sidebar:
        st.markdown("### Species search")
        selected = st.multiselect(
            "Search species",
            options,
            default=saved,
            format_func=label,
            max_selections=8,
            key="_species_widget",
            on_change=_sync,
            placeholder="Type a common or scientific name",
            help="Pick up to 8 species. Every question page filters or highlights "
            "its charts to your selection. Clear it to see all species.",
        )
    st.session_state["species_sel"] = selected
    return list(selected)


def banner(selected):
    if selected:
        st.info(
            "Species filter active: "
            + ", ".join(label(s) for s in selected)
            + ". Change or clear it in the sidebar."
        )


@st.cache_data(show_spinner="Loading selected species...")
def species_rows(species, columns):
    """Sightings for the given species only (filter pushed down into the parquet read)."""
    return pd.read_parquet(
        BIRDS_PATH,
        columns=list(columns),
        filters=[("species", "in", list(species))],
    )


@st.cache_data(show_spinner=False)
def _all_cells():
    return (
        pd.read_parquet(BIRDS_PATH, columns=["grid_lat", "grid_lng"])
        .dropna()
        .drop_duplicates()
    )


def species_map(selected):
    """Map of grid cells where the selected species were reported, over all observed cells."""
    rows = species_rows(tuple(selected), ("species", "grid_lat", "grid_lng")).dropna(
        subset=["grid_lat", "grid_lng"]
    )
    cells = (
        rows.groupby(["species", "grid_lat", "grid_lng"]).size().reset_index(name="sightings")
    )
    cells["label"] = cells["species"].map(label)

    x = alt.X("grid_lng:Q", scale=alt.Scale(zero=False), title="Longitude")
    y = alt.Y("grid_lat:Q", scale=alt.Scale(zero=False), title="Latitude")
    background = (
        alt.Chart(_all_cells())
        .mark_circle(size=8, color="#cbd5e1", opacity=0.6)
        .encode(x=x, y=y)
    )
    points = (
        alt.Chart(cells)
        .mark_circle(opacity=0.75)
        .encode(
            x=x,
            y=y,
            size=alt.Size(
                "sightings:Q", scale=alt.Scale(type="sqrt", range=[30, 400]), title="Sightings"
            ),
            color=alt.Color("label:N", title="Species"),
            tooltip=[
                alt.Tooltip("label:N", title="Species"),
                alt.Tooltip("sightings:Q", title="Sightings in cell", format=","),
                alt.Tooltip("grid_lat:Q", title="Lat"),
                alt.Tooltip("grid_lng:Q", title="Lng"),
            ],
        )
    )
    st.altair_chart(
        (background + points).properties(
            height=440,
            title=alt.TitleParams(
                text="Where the selected species are reported",
                subtitle=f"{len(cells):,} grid cells with a sighting; gray dots are all grid cells with any sighting",
            ),
        ),
        width="stretch",
    )
