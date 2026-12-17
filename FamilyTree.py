import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from datetime import datetime

# ============================================================
# 1. FILE
# ============================================================

file_path = r"C:\Users\basil\Desktop\Base\Other\Datasets\Family tree\FamilyTree.xlsx"

df = pd.read_excel(file_path)

# ============================================================
# 2. CLEAN COLUMN NAMES / VALUES
# ============================================================

df.columns = df.columns.str.strip()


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
# 3. BUILD FAMILY UNITS
# ============================================================
#
# Generate CoupleID and FamilyID here, so these columns do not
# need to exist in the Excel file.
#
# CoupleID follows the Excel formula:
# - No spouse: Name-Name
# - Spouse recorded: names are placed in alphabetical order
#
# FamilyID follows the Excel formula:
# - Each unique CoupleID receives one FamilyID
# - IDs are assigned in order of first appearance
#
# ============================================================


def make_couple_id(row):
    name = row["Name"]
    spouse = row["Spouse"]
    if not name:
        return ""
    if not spouse:
        return f"{name}-{name}"
    if name < spouse:
        return f"{name}-{spouse}"
    return f"{spouse}-{name}"


df["CoupleID"] = df.apply(make_couple_id, axis=1)

couple_order = pd.unique(df["CoupleID"])

couple_to_family = {
    couple_id: f"FAM-{index:03d}"
    for index, couple_id in enumerate(couple_order, start=1)
    if couple_id
}

df["FamilyID"] = df["CoupleID"].map(couple_to_family).fillna("")

families = {}

for _, row in df.iterrows():
    family_id = row["FamilyID"]
    if not family_id:
        continue

    name = row["Name"]
    gender = row["Gender"].upper()
    spouse = row["Spouse"]

    # Ignore self-spouses like:
    # Basil-Basil
    if spouse == name:
        spouse = ""

    # --------------------------------------------------------
    # First occurrence of a FamilyID wins.
    # Prevents duplicate FamilyID records.
    # --------------------------------------------------------

    if family_id not in families:
        families[family_id] = {
            "id": family_id,
            "name": name,
            "gender": gender,
            "spouse": spouse,
            "spouse_gender": "",
            "father": row["Father"],
            "mother": row["Mother"],
            "generation": row["Generation"],
            "birth": row["Birth"]
        }

# ============================================================
# 4. DETERMINE GENDER OF PEOPLE
# ============================================================

known_gender = {}

for family in families.values():
    if family["name"] and family["gender"] in {"M", "F"}:
        known_gender[family["name"]] = family["gender"]

# Infer spouse gender where possible
for family in families.values():
    spouse = family["spouse"]
    if not spouse:
        continue

    # Already known from another record
    if spouse in known_gender:
        family["spouse_gender"] = known_gender[spouse]

    # Infer from primary person's gender
    elif family["gender"] == "M":
        family["spouse_gender"] = "F"

    elif family["gender"] == "F":
        family["spouse_gender"] = "M"

    else:
        family["spouse_gender"] = ""

# ============================================================
# 5. FAMILY MEMBERS
# ============================================================

for family in families.values():
    family["members"] = [{"name": family["name"], "gender": family["gender"]}]
    if family["spouse"]:
        family["members"].append({
            "name": family["spouse"],
            "gender": family["spouse_gender"]
        })

# ============================================================
# 6. FIND PARENT FAMILY
# ============================================================
#
# IMPORTANT:
# The family itself MUST be excluded from the search.
#
# This fixes the FAM-001 -> FAM-001 self-parent problem.
# ============================================================


def find_parent_family(child_family_id, child_family):
    father = child_family["father"]
    mother = child_family["mother"]

    if not father and not mother:
        return None

    for family_id, family in families.items():
        # ----------------------------------------------------
        # CRITICAL FIX
        # ----------------------------------------------------

        if family_id == child_family_id:
            continue

        member_names = {member["name"] for member in family["members"]}

        # Both parents known
        if father and mother:
            if father in member_names and mother in member_names:
                return family_id

        # Only father known
        elif father:
            if father in member_names:
                return family_id

        # Only mother known
        elif mother:
            if mother in member_names:
                return family_id

    return None

# ============================================================
# 7. BUILD PARENT -> CHILD RELATIONSHIPS
# ============================================================

children = {family_id: [] for family_id in families}
parent_of = {}

for family_id, family in families.items():
    parent_family = find_parent_family(family_id, family)
    parent_of[family_id] = parent_family
    if parent_family is not None:
        children[parent_family].append(family_id)

# ============================================================
# 8. SORT CHILDREN BY BIRTH DATE
# ============================================================


def birth_date(family):
    try:
        date = pd.to_datetime(family["birth"], errors="coerce")
        if pd.isna(date):
            return datetime.max
        return date.to_pydatetime()
    except Exception:
        return datetime.max


for family_id in children:
    children[family_id].sort(key=lambda child_id: birth_date(families[child_id]))

# ============================================================
# 9. IDENTIFY ROOT FAMILIES
# ============================================================

roots = [
    family_id
    for family_id, parent_id in parent_of.items()
    if parent_id is None
]

print()
print("Root families:")
for root in roots:
    print(root, "->", families[root]["name"], "+", families[root]["spouse"])

# ============================================================
# 10. GENERATION NUMBERS
# ============================================================


def get_generation(family):
    try:
        return int(float(family["generation"]))
    except Exception:
        return None


generations = sorted({
    get_generation(family)
    for family in families.values()
    if get_generation(family) is not None
})

print()
print("Generations found:", generations)

# ============================================================
# 11. CALCULATE FAMILY WIDTH
# ============================================================

leaf_count = {}


def calculate_leaf_count(family_id):
    if family_id in leaf_count:
        return leaf_count[family_id]

    family_children = children.get(family_id, [])

    if not family_children:
        leaf_count[family_id] = 1
        return 1

    total = 0
    for child_id in family_children:
        total += calculate_leaf_count(child_id)

    leaf_count[family_id] = total
    return total


for root in roots:
    calculate_leaf_count(root)

# ============================================================
# 12. CALCULATE FAMILY X POSITIONS
# ============================================================
#
# Children are positioned first, then each parent is centred
# above its children. Extra horizontal spacing keeps couples
# and their connecting lines from appearing crowded.
#
# ============================================================

family_x = {}

X_SPACING = 5.8
ROOT_SPACING = 4.0


def assign_positions(family_id, left_x):
    family_children = children.get(family_id, [])

    # --------------------------------------------------------
    # No children
    # --------------------------------------------------------

    if not family_children:
        family_x[family_id] = left_x
        return left_x + X_SPACING

    # --------------------------------------------------------
    # Position children first
    # --------------------------------------------------------

    child_positions = []
    current_x = left_x

    for child_id in family_children:
        current_x = assign_positions(child_id, current_x)
        child_positions.append(family_x[child_id])

    # --------------------------------------------------------
    # Parent centred above children
    # --------------------------------------------------------

    family_x[family_id] = (min(child_positions) + max(child_positions)) / 2
    return current_x


# Position each independent root branch
current_x = 0

for root in roots:
    current_x = assign_positions(root, current_x)
    current_x += ROOT_SPACING

# ============================================================
# 13. FALLBACK FOR ANY UNPOSITIONED FAMILIES
# ============================================================

for family_id in families:
    if family_id not in family_x:
        family_x[family_id] = current_x
        current_x += X_SPACING

# ============================================================
# 14. GENERATION Y POSITIONS
# ============================================================

GENERATION_GAP = 3.4

generation_y = {}

for index, generation in enumerate(generations):
    generation_y[generation] = -index * GENERATION_GAP

# ============================================================
# 15. DRAW SETTINGS
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

# The reference tree uses compact rectangular boxes, generous
# spacing between branches, and thin, pale-green connectors.

BOX_WIDTH = 2.15
BOX_HEIGHT = 0.95
SPOUSE_GAP = 0.18

# ============================================================
# 16. COLORS
# ============================================================

# Male: muted pastel blue
MALE_FILL = "#D4E9F1"
MALE_EDGE = "#4A8CA3"

# Female: muted pastel pink
FEMALE_FILL = "#F6DCE3"
FEMALE_EDGE = "#C97B92"

# Unknown: light green
UNKNOWN_FILL = "#EEF5E5"
UNKNOWN_EDGE = "#739A43"

# Family connection lines
LINE_COLOR = "#B7CBAA"

# ============================================================
# 17. DRAW PERSON
# ============================================================


def draw_person(x, y, name, gender):
    if gender == "M":
        fill = MALE_FILL
        edge = MALE_EDGE
    elif gender == "F":
        fill = FEMALE_FILL
        edge = FEMALE_EDGE
    else:
        fill = UNKNOWN_FILL
        edge = UNKNOWN_EDGE

    box = FancyBboxPatch(
        (x - BOX_WIDTH / 2, y - BOX_HEIGHT / 2),
        BOX_WIDTH,
        BOX_HEIGHT,
        # Square corners, as in the manual family tree
        boxstyle="square,pad=0.025",
        linewidth=1.1,
        facecolor=fill,
        edgecolor=edge,
        zorder=3
    )
    ax.add_patch(box)

    # Slightly reduce the font for longer names so they stay
    # inside the person boxes.
    name_length = max(len(name), 1)
    font_size = min(10.0, max(7.5, 10.0 * 16 / name_length))

    ax.text(
        x,
        y,
        name,
        ha="center",
        va="center",
        fontsize=font_size,
        color="#333333",
        fontweight="bold",
        zorder=4
    )

# ============================================================
# 18. DRAW FAMILY / COUPLE
# ============================================================


def draw_family(family_id):
    family = families[family_id]
    x = family_x[family_id]
    generation = get_generation(family)
    y = generation_y[generation]

    # Keep the male on the left and female on the right,
    # matching the arrangement in the reference image.
    members = sorted(
        family["members"],
        key=lambda member: {"M": 0, "F": 1}.get(member["gender"], 2)
    )

    # --------------------------------------------------------
    # SINGLE PERSON
    # --------------------------------------------------------

    if len(members) == 1:
        draw_person(x, y, members[0]["name"], members[0]["gender"])
        return

    # --------------------------------------------------------
    # COUPLE
    # --------------------------------------------------------

    left_x = x - (BOX_WIDTH + SPOUSE_GAP) / 2
    right_x = x + (BOX_WIDTH + SPOUSE_GAP) / 2

    draw_person(left_x, y, members[0]["name"], members[0]["gender"])
    draw_person(right_x, y, members[1]["name"], members[1]["gender"])

    # Marriage line between the two person boxes

    ax.plot(
        [left_x + BOX_WIDTH / 2, right_x - BOX_WIDTH / 2],
        [y, y],
        color=LINE_COLOR,
        linewidth=1.15,
        zorder=2
    )

# ============================================================
# 19. DRAW FAMILY CONNECTIONS
# ============================================================
#
# Draw all connectors before drawing the person boxes. This
# keeps lines behind the boxes, as in the manual family tree.
#
# ============================================================

for parent_id, child_ids in children.items():
    if not child_ids:
        continue

    parent_family = families[parent_id]
    parent_x = family_x[parent_id]
    parent_y = generation_y[get_generation(parent_family)]

    child_positions = []

    for child_id in child_ids:
        child_family = families[child_id]
        child_x = family_x[child_id]
        child_y = generation_y[get_generation(child_family)]
        child_positions.append((child_x, child_y))

    # Bottom edge of the parent box / couple
    start_y = parent_y - BOX_HEIGHT / 2

    # Top edge of the children's boxes
    child_top_y = min(child_y + BOX_HEIGHT / 2 for _, child_y in child_positions)
    middle_y = (start_y + child_top_y) / 2

    # Vertical line down from the parent couple
    ax.plot(
        [parent_x, parent_x],
        [start_y, middle_y],
        color=LINE_COLOR,
        linewidth=1.15,
        zorder=1
    )

    # Horizontal sibling branch
    if len(child_positions) > 1:
        child_x_values = [child_x for child_x, _ in child_positions]
        ax.plot(
            [min(child_x_values), max(child_x_values)],
            [middle_y, middle_y],
            color=LINE_COLOR,
            linewidth=1.15,
            zorder=1
        )

    # Vertical line down to each child family
    for child_x, child_y in child_positions:
        ax.plot(
            [child_x, child_x],
            [middle_y, child_y + BOX_HEIGHT / 2],
            color=LINE_COLOR,
            linewidth=1.15,
            zorder=1
        )

# ============================================================
# 20. DRAW FAMILIES
# ============================================================

for generation in generations:
    generation_families = [
        family_id
        for family_id, family in families.items()
        if get_generation(family) == generation
    ]
    generation_families.sort(key=lambda family_id: family_x[family_id])

    for family_id in generation_families:
        draw_family(family_id)

# ============================================================
# 21. GENERATION LABELS
# ============================================================

# Keep the generation labels from the original layout, placed
# along the left side of the tree and centred on each row.
label_x = min(family_x.values()) - 1.55

for generation in generations:
    ax.text(
        label_x,
        generation_y[generation],
        f"Generation {generation}",
        ha="right",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#666666",
        zorder=5
    )

# ============================================================
# 22. FINAL LAYOUT
# ============================================================

ax.axis("off")

all_x = list(family_x.values())
all_y = list(generation_y.values())

# Include room for the outer person boxes and connection lines.
x_min = min(all_x) - 4
x_max = max(all_x) + 4
y_min = min(all_y) - 2.2
y_max = max(all_y) + 2.2

ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)

# Match the figure's physical aspect ratio to the data so the
# boxes stay rectangular rather than being stretched.
plot_width = x_max - x_min
plot_height = y_max - y_min

INCHES_PER_UNIT = 0.48
fig_width = plot_width * INCHES_PER_UNIT
fig_height = plot_height * INCHES_PER_UNIT

# Enlarge small trees without changing their aspect ratio.
scale_up = max(1, 10 / fig_width, 4.5 / fig_height)

fig.set_size_inches(fig_width * scale_up, fig_height * scale_up)

ax.set_aspect("equal", adjustable="box")

fig.patch.set_facecolor("white")
ax.set_facecolor("white")

plt.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03)

# ============================================================
# 23. SAVE
# ============================================================

output_file = r"C:\Users\basil\Desktop\Base\Other\Datasets\Family tree\FamilyTree.pdf"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

# ============================================================
# 24. SUMMARY
# ============================================================

print()
print("==========================================")
print(" FAMILY TREE CREATED SUCCESSFULLY")
print("==========================================")
print()

print("Generations:", generations)
print("Root families:", roots)
print("Total family units:", len(families))

print()
print("Saved to:")
print(output_file)