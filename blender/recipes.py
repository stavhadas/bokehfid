"""The 8 test scenes of Phase 1 Step 7, as data. No bpy here, so it can be tested without Blender.

World and image coordinates are those of layout.py: camera at the origin looking down -Z, +Y up,
depth along the optical axis, image positions in pixels from the top left.

A scene has a floor, sometimes a back wall, and a table or counter close to the camera (the floor
is only visible from about 2.5 m on). Objects are placed by image column, depth and real height:

    (model slug, "floor" or "table", column u px, depth m, height m, yaw degrees)

Lights are tiny glowing spheres at (u px, v px, depth m). Every scene has at least one nearer
than the 1.5 m focus plane, one between the two planes and one beyond 4 m.
"""

import random
import re

import layout

LIGHT_DIAMETER_PX = 5.0
LIGHT_EMISSION = 50.0
LIGHT_MARGIN_PX = 40
# Tried in this order when the requested position of a light is hidden by an object.
LIGHT_NUDGES_PX = ((0, 0), (0, -40), (-40, 0), (40, 0), (0, -80), (-80, 0), (80, 0), (0, -120))

# Jitter given by the seed.
_JITTER_PX = 12.0
_JITTER_DEPTH = 0.03
_JITTER_YAW_DEG = 12.0

# None of these is one of the calibration textures.
RECIPES = {
    "living_room_corner": {
        "hdri": "lythwood_room",
        "floor": {"texture": "wood_floor", "below_m": 0.9},
        "wall": {"texture": "painted_plaster_wall", "depth_m": 6.5, "u": (330, 1200)},
        "table": {"texture": "oak_wood_planks", "below_m": 0.24, "depth_m": (0.65, 1.5),
                  "x_m": (-0.45, 0.10)},
        "objects": [
            ("ceramic_vase_01", "table", 250, 1.15, 0.22, 0),
            ("book_encyclopedia_set_01", "table", 420, 1.40, 0.16, 20),
            ("brass_goblets", "table", 130, 0.85, 0.12, 0),
            ("ArmChair_01", "floor", 430, 3.6, 1.00, 25),
            ("sofa_02", "floor", 760, 5.3, 0.90, -20),
            ("potted_plant_01", "floor", 930, 3.0, 0.85, 0),
            ("side_table_01", "floor", 600, 4.6, 0.55, 0),
        ],
        "lights": [(150, 300, 0.9), (570, 250, 2.2), (320, 380, 3.0), (820, 300, 5.5),
                   (660, 180, 6.2)],
    },
    "desk_with_lamp": {
        "hdri": "reading_room",
        "floor": {"texture": "laminate_floor_02", "below_m": 0.9, "end_m": 12.0},
        "table": {"texture": "dark_wooden_planks", "below_m": 0.22, "depth_m": (0.62, 1.7),
                  "x_m": (-0.50, 0.45)},
        "objects": [
            ("desk_lamp_arm_01", "table", 810, 1.35, 0.45, -30),
            ("alarm_clock_01", "table", 560, 1.00, 0.12, 10),
            ("binder_notebook", "table", 330, 0.85, 0.04, 25),
            ("ceramic_vase_03", "table", 170, 1.45, 0.25, 0),
            ("SchoolChair_01", "floor", 190, 3.2, 0.90, 35),
            ("wooden_bookshelf_worn", "floor", 880, 7.0, 1.80, -15),
            ("painted_wooden_cabinet", "floor", 450, 8.5, 1.20, 0),
        ],
        "lights": [(250, 330, 0.8), (690, 260, 1.2), (430, 280, 2.6), (120, 220, 6.0),
                   (640, 360, 11.0)],
    },
    "garden_path": {
        "hdri": "residential_garden",
        "floor": {"texture": "grass_path_2", "below_m": 1.0, "end_m": 16.0},
        "table": {"texture": "concrete_pavers", "below_m": 0.28, "depth_m": (0.65, 1.3),
                  "x_m": (-0.50, -0.05)},
        "objects": [
            ("watering_can_metal_01", "table", 250, 1.00, 0.24, 60),
            ("garden_gnome", "floor", 720, 3.2, 0.45, -10),
            ("planter_box_02", "floor", 250, 4.0, 0.45, 15),
            ("shrub_01", "floor", 890, 5.0, 0.90, 0),
            ("tree_stump_01", "floor", 440, 6.5, 0.50, 0),
            ("potted_plant_02", "floor", 640, 8.0, 0.90, 0),
            ("painted_wooden_bench", "floor", 340, 10.0, 0.90, 10),
            ("tree_small_02", "floor", 860, 13.0, 3.00, 0),
        ],
        "lights": [(140, 420, 0.9), (610, 400, 2.4), (420, 330, 3.2), (760, 300, 6.0),
                   (230, 260, 9.0), (560, 370, 14.0)],
    },
    "kitchen_counter": {
        "hdri": "kiara_interior",
        "floor": {"texture": "terrazzo_tiles", "below_m": 0.9},
        "wall": {"texture": "white_plaster_02", "depth_m": 5.8, "u": (-200, 1200)},
        "table": {"texture": "marble_01", "below_m": 0.25, "depth_m": (0.62, 1.8),
                  "x_m": (-0.60, 0.55)},
        "objects": [
            ("bananas", "table", 210, 0.90, 0.10, 30),
            ("food_apple_01", "table", 430, 0.80, 0.08, 0),
            ("brass_pot_01", "table", 760, 1.20, 0.22, 0),
            ("wooden_bowl_01", "table", 560, 1.45, 0.09, 0),
            ("pot_enamel_01", "table", 320, 1.65, 0.20, -25),
            ("bar_chair_round_01", "floor", 930, 3.0, 0.90, 0),
            ("painted_wooden_cabinet_02", "floor", 200, 5.2, 1.60, 0),
            ("painted_wooden_shelves", "floor", 760, 5.4, 1.80, 0),
        ],
        "lights": [(120, 350, 0.8), (640, 320, 1.3), (480, 250, 2.8), (870, 220, 4.8),
                   (330, 200, 5.6)],
    },
    "workshop_bench": {
        "hdri": "small_workshop",
        "floor": {"texture": "concrete_floor_worn_001", "below_m": 0.9, "end_m": 13.0},
        "table": {"texture": "weathered_planks", "below_m": 0.24, "depth_m": (0.65, 1.6),
                  "x_m": (-0.55, 0.50)},
        "objects": [
            ("bench_vice_01", "table", 790, 1.20, 0.18, -35),
            ("vintage_hand_drill", "table", 420, 0.90, 0.10, 0),
            ("oil_tin", "table", 190, 1.40, 0.20, 0),
            ("metal_tool_chest", "floor", 190, 3.5, 1.00, 20),
            ("Barrel_01", "floor", 850, 4.5, 0.95, 0),
            ("wooden_crate_01", "floor", 520, 6.0, 0.60, 30),
            ("old_tyre", "floor", 650, 8.0, 0.70, 40),
            ("steel_frame_shelves_01", "floor", 330, 10.0, 2.00, 0),
        ],
        "lights": [(300, 340, 0.75), (620, 300, 2.0), (900, 250, 3.3), (150, 230, 6.5),
                   (560, 380, 12.0)],
    },
    "cafe_table": {
        "hdri": "comfy_cafe",
        "floor": {"texture": "plank_flooring", "below_m": 0.9, "end_m": 11.0},
        "table": {"texture": "rosewood_veneer1", "below_m": 0.23, "depth_m": (0.65, 1.45),
                  "x_m": (-0.36, 0.36)},
        "objects": [
            ("tea_set_01", "table", 530, 1.10, 0.16, 15),
            ("croissant", "table", 300, 0.80, 0.07, 40),
            ("carrot_cake", "table", 770, 0.92, 0.09, 0),
            ("round_wooden_table_01", "floor", 200, 4.0, 0.75, 0),
            ("painted_wooden_chair_01", "floor", 900, 3.2, 0.90, -40),
            ("dining_chair_02", "floor", 340, 5.2, 0.95, 30),
            ("bar_chair_round_01", "floor", 710, 7.0, 0.90, 0),
            ("CoffeeCart_01", "floor", 540, 9.0, 1.30, -20),
        ],
        "lights": [(160, 350, 0.9), (850, 330, 1.25), (650, 260, 2.6), (420, 230, 5.0),
                   (780, 200, 8.0), (270, 300, 10.5)],
    },
    "patio_plants": {
        "hdri": "lythwood_terrace",
        "floor": {"texture": "red_brick_pavers", "below_m": 1.0, "end_m": 15.0},
        "table": {"texture": "patio_tiles", "below_m": 0.30, "depth_m": (0.65, 1.4),
                  "x_m": (0.05, 0.55)},
        "objects": [
            ("potted_plant_04", "table", 780, 1.10, 0.30, 0),
            ("planter_pot_clay", "floor", 200, 3.0, 0.45, 0),
            ("pachira_aquatica_01", "floor", 340, 4.3, 1.40, 0),
            ("outdoor_table_chair_set_01", "floor", 620, 6.0, 0.90, 25),
            ("wooden_barrels_01", "floor", 880, 8.0, 1.00, 0),
            ("potted_plant_01", "floor", 140, 10.0, 1.00, 0),
            ("street_lamp_01", "floor", 760, 13.0, 3.00, 0),
        ],
        "lights": [(880, 400, 0.85), (300, 380, 2.2), (540, 300, 3.3), (120, 250, 5.5),
                   (660, 330, 9.0), (450, 240, 13.5)],
    },
    "study_shelf": {
        "hdri": "lythwood_lounge",
        "floor": {"texture": "plank_flooring_02", "below_m": 0.9},
        "wall": {"texture": "blue_plaster_wall", "depth_m": 7.0, "u": (-200, 700)},
        "table": {"texture": "old_wood_floor", "below_m": 0.22, "depth_m": (0.65, 1.7),
                  "x_m": (-0.45, 0.50)},
        "objects": [
            ("chess_set", "table", 610, 1.10, 0.10, 20),
            ("vintage_suitcase", "table", 190, 1.50, 0.20, 10),
            ("marble_bust_01", "table", 860, 1.35, 0.30, -20),
            ("wooden_display_shelves_01", "floor", 300, 6.5, 1.80, 0),
            ("GreenChair_01", "floor", 770, 3.6, 1.00, -30),
            ("Rockingchair_01", "floor", 530, 5.0, 1.05, 20),
            ("vintage_grandfather_clock_01", "floor", 930, 6.0, 1.90, -15),
        ],
        "lights": [(350, 370, 0.8), (740, 280, 1.2), (130, 260, 2.5), (560, 200, 4.8),
                   (420, 300, 6.6)],
    },
}

SCENE_IDS = tuple(RECIPES)


def is_helper(name: str, collections=()) -> bool:
    """Whether an object of a model file is not part of the model's look.

    Some Poly Haven .blend files carry rig handles with text labels, a stash sphere, lamp
    helpers and lower levels of detail. Their own file hides them; appending the objects does not
    keep that.

    Args:
        name: the object's name.
        collections: names of the collections that contain it.
    """
    # Blender adds .001 and so on when two files use the same name.
    names = [re.sub(r"\.\d{3}$", "", n) for n in (name, *collections)]
    if names[0].startswith(("wdg_", "Sphere_stash")):
        return True
    if any(n.lower().startswith(("wdg_", "hlp_", "hooks")) for n in names[1:]):
        return True
    return any(re.search(r"_LOD[1-9]$", n) for n in names)


def light_radius_m(depth_m: float) -> float:
    return LIGHT_DIAMETER_PX / 2 * depth_m / layout.focal_px()


def light_position(u: float, v: float, depth_m: float) -> dict:
    """A light at pixel (u, v): its world position, radius and size in the sharp image."""
    radius = light_radius_m(depth_m)
    return {
        "xyz": list(layout.pixel_to_world(u, v, depth_m)),
        "depth_m": depth_m,
        "radius_m": radius,
        "center_px": [u, v],
        "diameter_px": layout.projected_diameter_px(u, v, depth_m, radius),
    }


def build(scene_id: str, seed: int) -> dict:
    """The recipe with the seed's jitter and world coordinates.

    Raises:
        KeyError: if ``scene_id`` is not one of SCENE_IDS.
    """
    recipe = RECIPES[scene_id]
    rng = random.Random(seed)
    cam = layout.CAMERA

    def shift():
        return rng.uniform(-_JITTER_PX, _JITTER_PX)

    def scale():
        return 1 + rng.uniform(-_JITTER_DEPTH, _JITTER_DEPTH)

    floor = dict(recipe["floor"])
    wall = recipe.get("wall")
    wall = dict(wall) if wall else None
    # A wall ends the floor.
    if wall:
        floor["end_m"] = wall["depth_m"]
    table = recipe.get("table")

    objects = []
    for slug, support, u, depth, height, yaw in recipe["objects"]:
        u, depth = u + shift(), depth * scale()
        surface = table if support == "table" else floor
        x = (u - cam.width_px / 2) * depth / layout.focal_px()
        objects.append({
            "slug": slug,
            "support": support,
            "depth_m": depth,
            "height_m": height,
            "yaw_deg": yaw + rng.uniform(-_JITTER_YAW_DEG, _JITTER_YAW_DEG),
            # Bottom centre of the object, on its support.
            "xyz": [x, -surface["below_m"], -depth],
        })

    lights = []
    for index, (u, v, depth) in enumerate(recipe["lights"]):
        u, v, depth = u + shift(), v + shift(), depth * scale()
        lights.append({"id": index, **light_position(u, v, depth)})

    return {
        "scene_id": scene_id,
        "hdri": recipe["hdri"],
        "hdri_yaw_deg": recipe.get("hdri_yaw_deg", 0.0),
        "hdri_strength": recipe.get("hdri_strength", 1.0),
        "floor": floor,
        "wall": wall,
        "table": dict(table) if table else None,
        "objects": objects,
        "lights": lights,
    }


def assets() -> dict:
    """Every Poly Haven asset the recipes use, by type, sorted."""
    textures, models, hdris = set(), set(), set()
    for recipe in RECIPES.values():
        hdris.add(recipe["hdri"])
        models.update(obj[0] for obj in recipe["objects"])
        for name in ("floor", "wall", "table"):
            if recipe.get(name):
                textures.add(recipe[name]["texture"])
    return {"textures": sorted(textures), "models": sorted(models), "hdris": sorted(hdris)}
