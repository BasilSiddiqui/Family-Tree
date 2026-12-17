import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ============================================================
# 1. LOAD DATA
# ============================================================

file_path = r"C:\Users\basil\Desktop\Base\Other\Datasets\Family tree\FamilyTree.xlsx"
df = pd.read_excel(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# ============================================================
# 2. CLEAN DATA
# ============================================================

def clean(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in {"", "nan", "none", "n/a", "#n/a"}:
        return ""

    return value


for col in df.columns:
    df[col] = df[col].apply(clean)

# ============================================================
# 2.1. GENERATE COUPLEID AND FAMILYID
# ============================================================

def create_couple_id(row):
    name = row["Name"]
    spouse = row["Spouse"]

    if not name:
        return ""

    if not spouse:
        return f"{name}-{name}"

    first, second = sorted([name, spouse])
    return f"{first}-{second}"


# Generate CoupleID
df["CoupleID"] = df.apply(create_couple_id, axis=1)

# Generate FamilyID in order of first appearance of each CoupleID
unique_couples = (
    df.loc[df["CoupleID"].ne(""), "CoupleID"]
    .drop_duplicates()
)

couple_to_family = {
    couple_id: f"FAM-{i:03d}"
    for i, couple_id in enumerate(unique_couples, start=1)
}

df["FamilyID"] = df["CoupleID"].map(couple_to_family).fillna("")

# ============================================================
# 3. CLEAN GENERATION / GENDER
# ============================================================

df["Generation_num"] = pd.to_numeric(df["Generation"], errors="coerce")

generations = sorted(
    df["Generation_num"].dropna().unique().astype(int)
)

df["Gender"] = df["Gender"].str.upper()
df["Name"] = df["Name"].str.strip()
df["Spouse"] = df["Spouse"].str.strip()

# ============================================================
# 4. CONVERT DATES
# ============================================================

df["BirthDate"] = pd.to_datetime(df["Birth"], errors="coerce")
df["SpouseBirthDate"] = pd.to_datetime(df["Spouse birth"], errors="coerce")

# ============================================================
# 5. MARRIAGE FLAG
# ============================================================
# A person is considered married if a valid spouse is recorded.
# Blank spouses and self-spouses are excluded.
# ============================================================

df["Married"] = df["Spouse"].ne("") & df["Spouse"].ne(df["Name"])

# One row per distinct family ID that has a recorded spouse.
married_family_ids = set(
    df.loc[df["Married"], "FamilyID"].loc[lambda s: s.ne("")].unique()
)

# ============================================================
# 6. CURRENT AGE
# ============================================================

today = pd.Timestamp.today()
df["Age_calculated"] = np.nan

valid_birth = df["BirthDate"].notna()
df.loc[valid_birth, "Age_calculated"] = (
    (today - df.loc[valid_birth, "BirthDate"]).dt.days / 365.2425
).round(2)

# ============================================================
# 7. SPOUSAL AGE GAP
# ============================================================

df["AgeGap_calculated"] = np.nan

valid_spouse_birth = df["BirthDate"].notna() & df["SpouseBirthDate"].notna()
df.loc[valid_spouse_birth, "AgeGap_calculated"] = (
    (
        df.loc[valid_spouse_birth, "BirthDate"]
        - df.loc[valid_spouse_birth, "SpouseBirthDate"]
    ).dt.days.abs() / 365.2425
).round(2)

# ============================================================
# 8. BASIC OVERVIEW
# ============================================================

print("\n")
print("=" * 70)
print("FAMILY TREE EDA")
print("=" * 70)

print(f"\nTotal records: {len(df)}")
print(f"Total people with names: {df['Name'].ne('').sum()}")
print(f"Unique people names: {df.loc[df['Name'].ne(''), 'Name'].nunique()}")
print(f"People with recorded spouses: {df['Married'].sum()}")
print(f"People without recorded spouses: {(~df['Married']).sum()}")
print(f"Unique families with recorded spouses: {len(married_family_ids)}")

# ============================================================
# 9. PEOPLE BY GENERATION
# ============================================================

people_by_generation = (
    df[df["Generation_num"].notna()]
    .groupby("Generation_num")
    .size()
    .reindex(generations, fill_value=0)
    .rename("People")
    .reset_index()
)

print("\n")
print("=" * 70)
print("PEOPLE BY GENERATION")
print("=" * 70)
print(people_by_generation.to_string(index=False))

# ============================================================
# 10. MALES AND FEMALES BY GENERATION
# ============================================================

gender_generation = pd.crosstab(df["Generation_num"], df["Gender"])

for gender in ["M", "F"]:
    if gender not in gender_generation.columns:
        gender_generation[gender] = 0

gender_generation = (
    gender_generation[["M", "F"]]
    .reindex(generations, fill_value=0)
    .fillna(0)
    .astype(int)
)

gender_generation["Total"] = gender_generation["M"] + gender_generation["F"]

gender_generation["Male %"] = np.where(
    gender_generation["Total"] > 0,
    gender_generation["M"] / gender_generation["Total"] * 100,
    np.nan,
)

gender_generation["Female %"] = np.where(
    gender_generation["Total"] > 0,
    gender_generation["F"] / gender_generation["Total"] * 100,
    np.nan,
)

gender_generation[["Male %", "Female %"]] = gender_generation[
    ["Male %", "Female %"]
].round(1)

print("\n")
print("=" * 70)
print("MALES AND FEMALES BY GENERATION")
print("=" * 70)
print(gender_generation.to_string())

# ============================================================
# 11. MARRIAGE BY GENERATION
# ============================================================

marriage_generation = (
    df[df["Generation_num"].notna()]
    .groupby("Generation_num")
    .agg(Total_people=("Name", "size"), Married=("Married", "sum"))
    .reindex(generations, fill_value=0)
)

marriage_generation["Unmarried"] = (
    marriage_generation["Total_people"] - marriage_generation["Married"]
)

marriage_generation["Marriage_rate_%"] = np.where(
    marriage_generation["Total_people"] > 0,
    marriage_generation["Married"] / marriage_generation["Total_people"] * 100,
    np.nan,
).round(1)

print("\n")
print("=" * 70)
print("MARRIAGE BY GENERATION")
print("=" * 70)
print(marriage_generation.to_string())

# ============================================================
# 12. MARRIAGE BY GENDER AND GENERATION
# ============================================================

marriage_gender_generation = (
    df[df["Generation_num"].notna()]
    .groupby(["Generation_num", "Gender"])
    .agg(People=("Name", "size"), Married=("Married", "sum"))
)

marriage_gender_generation["Unmarried"] = (
    marriage_gender_generation["People"] - marriage_gender_generation["Married"]
)

marriage_gender_generation["Marriage_rate_%"] = np.where(
    marriage_gender_generation["People"] > 0,
    marriage_gender_generation["Married"] / marriage_gender_generation["People"] * 100,
    np.nan,
).round(1)

print("\n")
print("=" * 70)
print("MARRIAGE BY GENDER AND GENERATION")
print("=" * 70)
print(marriage_gender_generation.to_string())

# ============================================================
# 13. NUMBER OF COUPLES BY GENERATION
# ============================================================

couples_by_generation = (
    df[df["Married"] & df["FamilyID"].ne("")]
    .groupby("Generation_num")["FamilyID"]
    .nunique()
    .reindex(generations, fill_value=0)
    .rename("Couples")
)

print("\n")
print("=" * 70)
print("COUPLES BY GENERATION")
print("=" * 70)
print(couples_by_generation.to_string())

# ============================================================
# 14. AGE OF MARRIED PEOPLE
# ============================================================

married_with_age = df[df["Married"] & df["Age_calculated"].notna()]

if not married_with_age.empty:
    print("\n")
    print("=" * 70)
    print("AGE OF MARRIED PEOPLE")
    print("=" * 70)
    print(married_with_age["Age_calculated"].describe().round(2))

# ============================================================
# 15. SPOUSAL AGE GAP
# ============================================================

age_gap_data = (
    df[df["Married"] & df["AgeGap_calculated"].notna()]
    .drop_duplicates("FamilyID")  # One age-gap observation per couple
)

if not age_gap_data.empty:
    print("\n")
    print("=" * 70)
    print("SPOUSAL AGE GAP")
    print("=" * 70)
    print(age_gap_data["AgeGap_calculated"].describe().round(2))

# ============================================================
# 16. AGE GAP BY GENERATION
# ============================================================

age_gap_generation = (
    age_gap_data.groupby("Generation_num")["AgeGap_calculated"]
    .agg(Average="mean", Median="median", Minimum="min", Maximum="max")
    .reindex(generations)
    .round(2)
)

print("\n")
print("=" * 70)
print("SPOUSAL AGE GAP BY GENERATION")
print("=" * 70)
print(age_gap_generation.to_string())

# ============================================================
# 17. CHILDREN PER MARRIED FAMILY
# ============================================================
# A child is matched to a family using the recorded Father and
# Mother names. The family must have a recorded spouse.
# ============================================================

family_children = {family_id: 0 for family_id in married_family_ids}

# Build a lookup of parent pairs to FamilyID. Both name orders
# are supported, so Father/Mother order does not matter.
parent_pair_to_family = {}

for _, parent_row in df[df["Married"]].iterrows():
    parent_name = parent_row["Name"]
    parent_spouse = parent_row["Spouse"]
    family_id = parent_row["FamilyID"]

    if parent_name and parent_spouse and family_id:
        parent_pair_to_family[frozenset((parent_name, parent_spouse))] = family_id

for _, row in df.iterrows():
    father = row["Father"]
    mother = row["Mother"]

    if not father or not mother:
        continue

    parent_family = parent_pair_to_family.get(frozenset((father, mother)))

    if parent_family in family_children:
        family_children[parent_family] += 1

children_df = pd.DataFrame(
    list(family_children.items()),
    columns=["FamilyID", "Children"],
)

family_generation = (
    df[df["FamilyID"].isin(married_family_ids)]
    [["FamilyID", "Generation_num"]]
    .drop_duplicates("FamilyID")
)

children_df = children_df.merge(
    family_generation,
    on="FamilyID",
    how="left",
)

print("\n")
print("=" * 70)
print("CHILDREN PER MARRIED FAMILY")
print("=" * 70)

if not children_df.empty:
    print(children_df["Children"].describe().round(2))
else:
    print("No families with recorded spouses were found.")

# ============================================================
# 18. LARGEST FAMILIES
# ============================================================

family_names = (
    df[df["Married"] & df["FamilyID"].ne("")]
    [["FamilyID", "Name", "Spouse"]]
    .drop_duplicates("FamilyID")
)

largest_families = (
    children_df.sort_values("Children", ascending=False)
    .head(10)
    .merge(family_names, on="FamilyID", how="left")
)

print("\n")
print("=" * 70)
print("TOP 10 FAMILIES BY NUMBER OF CHILDREN")
print("=" * 70)

if not largest_families.empty:
    print(
        largest_families[["FamilyID", "Name", "Spouse", "Children"]]
        .to_string(index=False)
    )
else:
    print("No married families were available to rank.")

# ============================================================
# 19. BIRTHS BY YEAR
# ============================================================

birth_years = (
    df.loc[df["BirthDate"].notna(), "BirthDate"]
    .dt.year
    .value_counts()
    .sort_index()
)

print("\n")
print("=" * 70)
print("BIRTHS BY YEAR")
print("=" * 70)
print(birth_years.to_string())

# Group births by decade for a cleaner long-term visual.
birth_decades = (
    (df.loc[df["BirthDate"].notna(), "BirthDate"].dt.year // 10 * 10)
    .value_counts()
    .sort_index()
)

# ============================================================
# 20. GENERATION BIRTH YEAR RANGE
# ============================================================

generation_birth_years = (
    df[df["BirthDate"].notna() & df["Generation_num"].notna()]
    .assign(BirthYear=lambda x: x["BirthDate"].dt.year)
    .groupby("Generation_num")["BirthYear"]
    .agg(Earliest="min", Latest="max")
)

print("\n")
print("=" * 70)
print("BIRTH YEAR RANGE BY GENERATION")
print("=" * 70)
print(generation_birth_years.to_string())

# ============================================================
# 21. DATA QUALITY
# ============================================================

print("\n")
print("=" * 70)
print("DATA QUALITY")
print("=" * 70)

print(f"Missing names: {df['Name'].eq('').sum()}")
print(f"Missing gender: {df['Gender'].eq('').sum()}")
print(f"Missing birth dates: {df['BirthDate'].isna().sum()}")
print(f"Missing generation: {df['Generation_num'].isna().sum()}")
print(f"Missing spouses: {(~df['Married']).sum()}")

# ============================================================
#                         CHARTS
# ============================================================

# A consistent palette and restrained styling make the charts
# easier to compare without adding unnecessary decoration.

MALE_COLOR = "#5B8DB8"
FEMALE_COLOR = "#D987A8"
PEOPLE_COLOR = "#6D91A8"
MARRIED_COLOR = "#5A9B86"
UNMARRIED_COLOR = "#D9E0E5"
FAMILY_COLOR = "#7D9B70"
ACCENT_COLOR = "#C18A50"
GRID_COLOR = "#E7ECEF"
TEXT_COLOR = "#34414A"

plt.rcParams.update({
    "figure.figsize": (9, 5.2),
    "figure.dpi": 110,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT_COLOR,
    "axes.labelsize": 10,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "text.color": TEXT_COLOR,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#C8D0D5",
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
})


def format_axis(ax, grid_axis="y"):
    """Apply the same light grid and clean axes to each chart."""
    ax.set_axisbelow(True)
    ax.grid(
        axis=grid_axis,
        color=GRID_COLOR,
        linestyle="-",
        linewidth=0.8,
    )
    ax.tick_params(axis="both", length=0, pad=7)
    ax.margins(x=0.08)


def hide_count_scale(ax):
    """Hide a redundant count axis when each bar is directly labelled."""
    ax.set_ylabel("")
    ax.tick_params(axis="y", left=False, labelleft=False)


def add_bar_labels(ax, bars, fmt="{:.0f}", padding=3, fontsize=9, color=TEXT_COLOR):
    """Add readable labels above bars."""
    labels = []
    for bar in bars:
        height = bar.get_height()
        labels.append("" if not np.isfinite(height) else fmt.format(height))

    ax.bar_label(
        bars,
        labels=labels,
        padding=padding,
        fontsize=fontsize,
        color=color,
    )


def finish_chart(fig, ax, grid_axis="y"):
    format_axis(ax, grid_axis=grid_axis)
    fig.tight_layout()
    plt.show()


# ============================================================
# 1. PEOPLE BY GENERATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.2))

x_labels = [f"Generation {int(g)}" for g in people_by_generation["Generation_num"]]
bars = ax.bar(
    x_labels,
    people_by_generation["People"],
    width=0.58,
    color=PEOPLE_COLOR,
    edgecolor="white",
    linewidth=0.8,
)

ax.set_title("People Across Generations", pad=16)
ax.set_xlabel("")
hide_count_scale(ax)
ax.tick_params(axis="x", rotation=0)
add_bar_labels(ax, bars)
finish_chart(fig, ax)

# ============================================================
# 2. MALE VS FEMALE BY GENERATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(gender_generation))
width = 0.34

male_bars = ax.bar(
    x - width / 2,
    gender_generation["M"],
    width,
    color=MALE_COLOR,
    label="Male",
    edgecolor="white",
    linewidth=0.7,
)

female_bars = ax.bar(
    x + width / 2,
    gender_generation["F"],
    width,
    color=FEMALE_COLOR,
    label="Female",
    edgecolor="white",
    linewidth=0.7,
)

ax.set_title("Male and Female Population by Generation", pad=16)
ax.set_xlabel("Generation")
hide_count_scale(ax)
ax.set_xticks(x)
ax.set_xticklabels([str(int(g)) for g in gender_generation.index])
add_bar_labels(ax, male_bars, padding=3, fontsize=8)
add_bar_labels(ax, female_bars, padding=3, fontsize=8)
finish_chart(fig, ax)

# ============================================================
# 3. GENDER COMPOSITION BY GENERATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(gender_generation))
male_pct = gender_generation["Male %"].fillna(0).to_numpy()
female_pct = gender_generation["Female %"].fillna(0).to_numpy()

ax.bar(
    x,
    male_pct,
    width=0.58,
    color=MALE_COLOR,
    label="Male",
    edgecolor="white",
    linewidth=0.7,
)
ax.bar(
    x,
    female_pct,
    bottom=male_pct,
    width=0.58,
    color=FEMALE_COLOR,
    label="Female",
    edgecolor="white",
    linewidth=0.7,
)

for i, (male_value, female_value) in enumerate(zip(male_pct, female_pct)):
    if male_value >= 8:
        ax.text(i, male_value / 2, f"M {male_value:.0f}%", ha="center", va="center",
                color="white", fontsize=8, fontweight="bold")
    if female_value >= 8:
        ax.text(i, male_value + female_value / 2, f"F {female_value:.0f}%", ha="center",
                va="center", color="white", fontsize=8, fontweight="bold")

ax.set_title("Gender Composition Within Each Generation", pad=16)
ax.set_xlabel("Generation")
ax.set_ylabel("Share of people")
ax.set_xticks(x)
ax.set_xticklabels([str(int(g)) for g in gender_generation.index])
ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set_yticks(np.arange(0, 101, 20))
finish_chart(fig, ax)

# ============================================================
# 4. MARRIED VS UNMARRIED BY GENERATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(marriage_generation))
married_values = marriage_generation["Married"].to_numpy()
unmarried_values = marriage_generation["Unmarried"].to_numpy()

ax.bar(
    x,
    married_values,
    width=0.58,
    color=MARRIED_COLOR,
    label="Recorded spouse",
    edgecolor="white",
    linewidth=0.7,
)
ax.bar(
    x,
    unmarried_values,
    bottom=married_values,
    width=0.58,
    color=UNMARRIED_COLOR,
    label="No recorded spouse",
    edgecolor="white",
    linewidth=0.7,
)

for i, (married_value, unmarried_value) in enumerate(zip(married_values, unmarried_values)):
    if married_value > 0:
        ax.text(i, married_value / 2, f"{int(married_value)}", ha="center", va="center",
                color="white", fontsize=8, fontweight="bold")
    if unmarried_value > 0:
        ax.text(i, married_value + unmarried_value / 2, f"{int(unmarried_value)}",
                ha="center", va="center", color=TEXT_COLOR, fontsize=8)

ax.set_title("Recorded Marital Status by Generation", pad=16)
ax.set_xlabel("Generation")
hide_count_scale(ax)
ax.set_xticks(x)
ax.set_xticklabels([str(int(g)) for g in marriage_generation.index])
ax.legend(frameon=False, ncol=2, loc="upper right")
finish_chart(fig, ax)

# ============================================================
# 5. MARRIAGE RATE BY GENERATION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5.2))
x = marriage_generation.index.to_numpy(dtype=int)
y = marriage_generation["Marriage_rate_%"].to_numpy(dtype=float)

ax.plot(
    x,
    y,
    color=MARRIED_COLOR,
    marker="o",
    markersize=7,
    linewidth=2.5,
    markeredgecolor="white",
    markeredgewidth=1.3,
)

for xi, yi in zip(x, y):
    if np.isfinite(yi):
        ax.annotate(
            f"{yi:.1f}%",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=MARRIED_COLOR,
        )

ax.set_title("Recorded Marriage Rate Across Generations", pad=16)
ax.set_xlabel("Generation")
ax.set_ylabel("People with a recorded spouse")
ax.set_xticks(x)
ax.set_ylim(0, 105)
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set_yticks(np.arange(0, 101, 20))
finish_chart(fig, ax)

# ============================================================
# 6. MARRIAGE RATE BY GENDER AND GENERATION
# ============================================================

marriage_gender_plot = marriage_gender_generation.reset_index()
marriage_gender_plot = marriage_gender_plot[
    marriage_gender_plot["Gender"].isin(["M", "F"])
]

pivot_marriage_gender = marriage_gender_plot.pivot(
    index="Generation_num",
    columns="Gender",
    values="Marriage_rate_%",
).reindex(generations)

for gender in ["M", "F"]:
    if gender not in pivot_marriage_gender.columns:
        pivot_marriage_gender[gender] = np.nan

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(pivot_marriage_gender))

male_bars = ax.bar(
    x - width / 2,
    pivot_marriage_gender["M"],
    width,
    color=MALE_COLOR,
    label="Male",
    edgecolor="white",
    linewidth=0.7,
)
female_bars = ax.bar(
    x + width / 2,
    pivot_marriage_gender["F"],
    width,
    color=FEMALE_COLOR,
    label="Female",
    edgecolor="white",
    linewidth=0.7,
)

ax.set_title("Recorded Marriage Rate by Gender and Generation", pad=16)
ax.set_xlabel("Generation")
ax.set_ylabel("Marriage rate")
ax.set_xticks(x)
ax.set_xticklabels([str(int(g)) for g in pivot_marriage_gender.index])
ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set_yticks(np.arange(0, 101, 20))
add_bar_labels(ax, male_bars, fmt="{:.0f}%", padding=3, fontsize=8)
add_bar_labels(ax, female_bars, fmt="{:.0f}%", padding=3, fontsize=8)
finish_chart(fig, ax)

# ============================================================
# 7. SPOUSAL AGE GAP BY GENERATION
# ============================================================

if not age_gap_data.empty:
    age_gap_plot = []
    age_gap_labels = []

    for generation in generations:
        values = age_gap_data.loc[
            age_gap_data["Generation_num"] == generation,
            "AgeGap_calculated",
        ].dropna()

        if not values.empty:
            age_gap_plot.append(values.to_numpy())
            age_gap_labels.append(str(int(generation)))

    if age_gap_plot:
        fig, ax = plt.subplots(figsize=(9, 5.2))
        box = ax.boxplot(
            age_gap_plot,
            labels=age_gap_labels,
            patch_artist=True,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": ACCENT_COLOR,
                "markeredgecolor": "white",
                "markersize": 5,
            },
            medianprops={"color": "#34414A", "linewidth": 1.8},
            whiskerprops={"color": "#8A969E", "linewidth": 1.2},
            capprops={"color": "#8A969E", "linewidth": 1.2},
            flierprops={
                "marker": "o",
                "markerfacecolor": "#AAB5BC",
                "markeredgecolor": "none",
                "markersize": 4,
                "alpha": 0.6,
            },
        )

        for patch in box["boxes"]:
            patch.set_facecolor("#DCE8F0")
            patch.set_edgecolor(MALE_COLOR)
            patch.set_linewidth(1.2)

        ax.set_title("Spousal Age Difference by Generation", pad=16)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Absolute age difference (years)")
        finish_chart(fig, ax)

# ============================================================
# 8. NUMBER OF CHILDREN PER MARRIED FAMILY
# ============================================================

if not children_df.empty:
    children_counts = (
        children_df["Children"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.bar(
        children_counts.index.astype(int).astype(str),
        children_counts.values,
        width=0.62,
        color=FAMILY_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_title("Number of Children in Each Married Family", pad=16)
    ax.set_xlabel("Number of children")
    hide_count_scale(ax)
    add_bar_labels(ax, bars)
    finish_chart(fig, ax)

# ============================================================
# 9. AVERAGE CHILDREN PER MARRIED FAMILY BY GENERATION
# ============================================================

if not children_df.empty:
    avg_children_generation = (
        children_df.groupby("Generation_num")["Children"]
        .mean()
        .reindex(generations)
        .dropna()
    )

    if not avg_children_generation.empty:
        fig, ax = plt.subplots(figsize=(9, 5.2))
        bars = ax.bar(
            [str(int(g)) for g in avg_children_generation.index],
            avg_children_generation.values,
            width=0.58,
            color=FAMILY_COLOR,
            edgecolor="white",
            linewidth=0.8,
        )

        ax.set_title("Average Number of Children per Married Family", pad=16)
        ax.set_xlabel("Generation")
        hide_count_scale(ax)
        add_bar_labels(ax, bars, fmt="{:.1f}")
        finish_chart(fig, ax)

# ============================================================
# 10. BIRTHS BY DECADE
# ============================================================

if not birth_decades.empty:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    decade_labels = [f"{int(decade)}s" for decade in birth_decades.index]
    bars = ax.bar(
        decade_labels,
        birth_decades.values,
        width=0.72,
        color=PEOPLE_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_title("Recorded Births by Decade", pad=16)
    ax.set_xlabel("Birth decade")
    hide_count_scale(ax)
    ax.tick_params(axis="x", rotation=35)
    add_bar_labels(ax, bars, fontsize=8)
    finish_chart(fig, ax)

# ============================================================
# 11. CURRENT AGE DISTRIBUTION
# ============================================================

age_data = df["Age_calculated"].dropna()
age_data = age_data[age_data >= 0]

if not age_data.empty:
    age_bins = list(range(0, 101, 10)) + [np.inf]
    age_labels = [
        "0–9", "10–19", "20–29", "30–39", "40–49",
        "50–59", "60–69", "70–79", "80–89", "90–99", "100+",
    ]

    age_groups = pd.cut(
        age_data,
        bins=age_bins,
        labels=age_labels,
        right=False,
    )

    age_group_counts = (
        age_groups.value_counts()
        .reindex(age_labels)
        .fillna(0)
        .astype(int)
    )

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(
        age_group_counts.index,
        age_group_counts.values,
        width=0.68,
        color=ACCENT_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_title("Current Age Profile", pad=16)
    ax.set_xlabel("Age group (years)")
    hide_count_scale(ax)
    add_bar_labels(ax, bars)
    finish_chart(fig, ax)

# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 70)
print("EDA COMPLETE")
print("=" * 70)
