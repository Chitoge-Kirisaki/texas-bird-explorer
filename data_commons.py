"""Datasets the Vis Agent can use to answer questions about Texas bird sightings.

All data comes from the team bucket (gs://cs329e-fall2026rocketlabs/processed):
  - birddb_enriched.parquet: ~2M eBird sightings (Jan, May, Oct 2024) joined to
    SimpleMaps ZIP data on a rounded lat/lng grid.
  - zip_summary.parquet: one row per grid cell.

The raw sightings table is too large to hand to the agent, so this file builds
small summary tables from it. Each one answers one or two research questions.
"""

import pandas as pd
import streamlit as st

BUCKET = "gs://cs329e-fall2026rocketlabs/processed"
BIRDS_PATH = f"{BUCKET}/birddb_enriched.parquet"
ZIP_SUMMARY_PATH = f"{BUCKET}/zip_summary.parquet"

AREA_TYPES = ["Rural", "Suburban", "Urban"]
DENSITY_BINS = [0, 50, 500, float("inf")]
MONTH_NAMES = {1: "Jan", 5: "May", 10: "Oct"}

# Common names for frequently reported species. Species not listed here get
# their scientific name as the common name.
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


# Shown to the model by select_dataset so it can pick the right table.
# Keys must match the keys returned by load_prepare_datasets().
DATASET_DESCRIPTIONS = {
    "grid_cell_diversity": (
        "Bird diversity and population per map grid cell in Texas. "
        "One row = one ~0.1 degree latitude/longitude grid cell that contains at least one ZIP code centroid. "
        "Time range: eBird sightings from January, May, and October 2024 only. "
        "Key columns: grid_lat/grid_lng (cell center), county_name, timezone, "
        "species_diversity (number of distinct species reported in the cell), "
        "total_sightings (number of sighting records), avg_individual_count (average birds per sighting), "
        "population, density (people per square km), "
        "area_type (Rural < 50, Suburban 50-500, Urban >= 500 people per square km). "
        "Use for questions about where diversity is highest, or how diversity and birds per sighting relate to population density."
    ),
    "species_by_county": (
        "How often each bird species is reported in each Texas county, compared with the statewide rate. "
        "One row = one species in one county. "
        "Time range: January, May, and October 2024 combined. "
        "Key columns: county_name, timezone, species (scientific name), common_name, "
        "sightings (records of that species in the county), county_share (species' share of the county's sightings), "
        "statewide_share (species' share of all Texas sightings), "
        "lift (county_share / statewide_share; above 1 means more common in that county than statewide). "
        "Contains tens of thousands of rows, so filter to a few counties or species, or aggregate, before charting. "
        "Use for questions about which species are concentrated in particular counties or timezones."
    ),
    "species_by_area_month": (
        "Bird sightings broken down by species, area type, and month. "
        "One row = one species in one area type (Rural, Suburban, Urban) in one month. "
        "Time range: only three months exist: Jan, May, and Oct 2024; there is no data for other months or years. "
        "Key columns: species (scientific name), common_name, area_type, month (1, 5, or 10), month_label (Jan, May, Oct), "
        "sightings (sighting records), individuals (total birds counted), "
        "avg_individual_count (individuals / sightings). "
        "Use for questions about seasonal timing, urban vs. rural differences, or birds per sighting by area type."
    ),
    "species_spread": (
        "How widely each bird species is found across Texas. "
        "One row = one species. "
        "Time range: January, May, and October 2024 combined. "
        "Key columns: species (scientific name), common_name, sightings (total records statewide), "
        "grid_cells (number of grid cells where it was reported), "
        "pct_cells (grid_cells as a share of all grid cells with any sighting, 0-1), "
        "counties (number of counties where it was reported). "
        "Use for questions about the most or least widespread species, or rarity vs. how often a species is reported."
    ),
}


def common_name(species):
    return COMMON_NAMES.get(species, species)


def area_type(density):
    return pd.cut(density, bins=DENSITY_BINS, labels=AREA_TYPES, right=False)


def load_birds():
    """The raw sightings, with only the columns the summaries need."""
    birds = pd.read_parquet(
        BIRDS_PATH,
        columns=[
            "species", "month", "individualCount", "grid_lat", "grid_lng",
            "county_name", "timezone", "density", "zip_count",
        ],
    )
    return birds.dropna(subset=["species"])


def get_grid_cell_diversity():
    df = pd.read_parquet(ZIP_SUMMARY_PATH)
    df = df.dropna(subset=["density", "species_diversity"])
    df["area_type"] = area_type(df["density"]).astype(str)
    return df[[
        "grid_lat", "grid_lng", "county_name", "timezone", "species_diversity",
        "total_sightings", "avg_individual_count", "population", "density", "area_type",
    ]]


def get_species_by_county(birds):
    # Only sightings that matched a ZIP grid cell have a county.
    matched = birds.dropna(subset=["zip_count", "county_name"])

    df = (
        matched.groupby(["county_name", "species"])
        .agg(sightings=("species", "size"), timezone=("timezone", "first"))
        .reset_index()
    )
    df["county_share"] = df["sightings"] / df.groupby("county_name")["sightings"].transform("sum")
    statewide_share = matched["species"].value_counts(normalize=True)
    df["statewide_share"] = df["species"].map(statewide_share)
    df["lift"] = df["county_share"] / df["statewide_share"]
    df["common_name"] = df["species"].map(common_name)
    return df[[
        "county_name", "timezone", "species", "common_name", "sightings",
        "county_share", "statewide_share", "lift",
    ]]


def get_species_by_area_month(birds):
    df = birds.dropna(subset=["zip_count", "density"]).copy()
    df = df[df["month"].isin(MONTH_NAMES)]
    df["area_type"] = area_type(df["density"])
    # Missing counts were filled with 1 during data preparation.
    df["individualCount"] = df["individualCount"].fillna(1)

    df = (
        df.groupby(["species", "area_type", "month"], observed=True)
        .agg(sightings=("species", "size"), individuals=("individualCount", "sum"))
        .reset_index()
    )
    df["area_type"] = df["area_type"].astype(str)
    df["month_label"] = df["month"].map(MONTH_NAMES)
    df["avg_individual_count"] = df["individuals"] / df["sightings"]
    df["common_name"] = df["species"].map(common_name)
    return df[[
        "species", "common_name", "area_type", "month", "month_label",
        "sightings", "individuals", "avg_individual_count",
    ]]


def get_species_spread(birds):
    located = birds.dropna(subset=["grid_lat", "grid_lng"])
    total_cells = len(located[["grid_lat", "grid_lng"]].drop_duplicates())

    sightings = located.groupby("species").size().rename("sightings")
    grid_cells = (
        located[["species", "grid_lat", "grid_lng"]].drop_duplicates()
        .groupby("species").size().rename("grid_cells")
    )
    counties = located.groupby("species")["county_name"].nunique().rename("counties")

    df = pd.concat([sightings, grid_cells, counties], axis=1).reset_index()
    df["pct_cells"] = df["grid_cells"] / total_cells
    df["common_name"] = df["species"].map(common_name)
    return df[["species", "common_name", "sightings", "grid_cells", "pct_cells", "counties"]]


@st.cache_data(show_spinner="Loading bird datasets...")
def load_prepare_datasets():
    birds = load_birds()
    return {
        "grid_cell_diversity": get_grid_cell_diversity(),
        "species_by_county": get_species_by_county(birds),
        "species_by_area_month": get_species_by_area_month(birds),
        "species_spread": get_species_spread(birds),
    }


if __name__ == "__main__":
    # Quick check: python data_commons.py
    for name, df in load_prepare_datasets().items():
        print(f"\n{name}: {len(df):,} rows")
        print(df.head(3).to_string())
