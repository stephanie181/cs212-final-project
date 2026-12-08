"""
    Stephanie Rodriguez
    12/07/2026
    Used Claude.ai for debugging and tutoring

    Sorts the household-products dataset folders into six groups
    (cardboard, glass, metal, paper, plastic, trash) in dataset-six.
"""

import os
import shutil
import random

source_dir = "household-products/images/images"
dest_dir = "dataset-six"

groups = {
    "cardboard": ["cardboard_boxes", "cardboard_packaging"],
    "glass": ["glass_beverage_bottles", "glass_cosmetic_containers",
              "glass_food_jars"],
    "metal": ["aerosol_cans", "aluminum_food_cans",
              "aluminum_soda_cans", "steel_food_cans"],
    "paper": ["magazines", "newspaper", "office_paper"],
    "plastic": ["plastic_detergent_bottles", "plastic_food_containers",
                "plastic_shopping_bags", "plastic_soda_bottles",
                "plastic_water_bottles"],
    "trash": ["clothing", "disposable_plastic_cutlery", "paper_cups",
              "plastic_cup_lids",
              "plastic_straws", "plastic_trash_bags", "shoes",
              "styrofoam_cups", "styrofoam_food_containers"]
}

for group, folders in groups.items():
    os.makedirs(os.path.join(dest_dir, group), exist_ok=True)
    for folder in folders:
        folder_path = os.path.join(source_dir, folder)
        paths = []
        for root, dirs, files in os.walk(folder_path):
            for file_name in files:
                if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(root, file_name))
        random.shuffle(paths)
        if group == "trash":
            paths = paths[:200]
        for src in paths:
            sub = os.path.basename(os.path.dirname(src))
            dst = os.path.join(
                dest_dir, group,
                folder + "_" + sub + "_" + os.path.basename(src))
            shutil.copy(src, dst)
