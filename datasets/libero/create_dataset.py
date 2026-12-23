import os
import re
import subprocess
from pathlib import Path

# --- 1. 기본 설정 (사용자 환경에 맞게 수정) ---
LIBERO_ROOT = Path.cwd()  # 현재 디렉토리를 LIBERO 루트로 가정
BDDL_ROOT = LIBERO_ROOT / "libero_10"
CUSTOM_BDDL_ROOT = LIBERO_ROOT / "custom_bddl_files"
CUSTOM_DATASET_ROOT = LIBERO_ROOT / "custom_datasets"

# libero_10 태스크 목록 (BDDL 파일 이름 기준)
# 각 태스크에서 바꿀 객체를 특정하기 위해 정규표현식 사용
TASKS = {
    "task1": {"bddl": "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.bddl",
              "objects": ["alphabet_soup", "tomato_sauce"]},
    "task2": {"bddl": "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket.bddl",
              "objects": ["cream_cheese_box", "butter"]},
    "task3": {"bddl": "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl",
              "objects": ["moka_pot_1"]},
    "task4": {"bddl": "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.bddl",
              "objects": ["black_bowl"]},
    "task5": {"bddl": "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate.bddl",
        "objects": ["white_mug", "yellow_and_white_mug"]},
    "task6": {"bddl": "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.bddl",
              "objects": ["book_3"]},
    "task7": {
        "bddl": "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate.bddl",
        "objects": ["white_mug_1", "chocolate_pudding_box"]},
    "task8": {"bddl": "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.bddl",
              "objects": ["alphabet_soup", "cream_cheese_box"]},
    "task9": {"bddl": "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove.bddl",
              "objects": ["moka_pot_1", "moka_pot_2"]},
    "task10": {"bddl": "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.bddl",
               "objects": ["yellow_and_white_mug_1"]},
}
# 사용자 정의 객체 교체 규칙
# task1: alphabet_soup -> tomato_sauce / tomato_sauce -> cream_cheese_box
# task2: cream_cheese_box -> butter / butter -> alphabet_soup
# task3: moka_pot_1 -> black_bowl
# task4: black_bowl -> moka_pot_1
# task5: white_mug <-> yellow_and_white_mug (순서만 바꾸기)
# task6: book_3 -> cream_cheese_box
# task7: white_mug_1 <-> chocolate_pudding_box (순서만 바꾸기)
# task8: alphabet_soup -> butter / cream_cheese_box -> alphabet_soup
# task9: moka_pot_1 -> yellow_and_white_mug_1 / moka_pot_2 -> yellow_and_white_mug_2
# task10: yellow_and_white_mug_1 -> moka_pot_1

CUSTOM_REPLACEMENTS = {
    "task1": {"alphabet_soup": "tomato_sauce", "tomato_sauce": "cream_cheese_box"},
    "task2": {"cream_cheese_box": "butter", "butter": "alphabet_soup"},
    "task3": {"moka_pot_1": "black_bowl"},
    "task4": {"black_bowl": "moka_pot_1"},
    "task5": {"white_mug": "yellow_and_white_mug", "yellow_and_white_mug": "white_mug"},  # 순서 바꾸기
    "task6": {"book_3": "cream_cheese_box"},
    "task7": {"white_mug_1": "chocolate_pudding_box", "chocolate_pudding_box": "white_mug_1"},  # 순서 바꾸기
    "task8": {"alphabet_soup": "butter", "cream_cheese_box": "alphabet_soup"},
    "task9": {"moka_pot_1": "yellow_and_white_mug_1", "moka_pot_2": "yellow_and_white_mug_2"},
    "task10": {"yellow_and_white_mug_1": "moka_pot_1"},
}

def get_object_pool():
    """libero_10의 모든 태스크에서 조작 가능한 객체 목록을 생성합니다."""
    pool = set()
    for task_info in TASKS.values():
        for obj in task_info["objects"]:
            pool.add(obj)
    return list(pool)


def generate_custom_bddl(original_bddl_path, objects_to_replace, replacement_dict):
    """원본 BDDL 파일과 교체 규칙을 받아 커스텀 BDDL을 생성합니다."""
    with open(original_bddl_path, "r") as f:
        content = f.read()

    # 객체 이름 치환 (동시에 모든 치환을 처리하기 위해 임시 마커 사용)
    # 먼저 모든 원본 객체를 임시 마커로 변경
    temp_content = content
    temp_markers = {}
    for i, old_obj in enumerate(objects_to_replace):
        if old_obj in replacement_dict:
            temp_marker = f"__TEMP_MARKER_{i}__"
            temp_markers[temp_marker] = replacement_dict[old_obj]
            temp_content = re.sub(r'\b' + old_obj + r'\b', temp_marker, temp_content)
    
    # 임시 마커를 최종 객체로 변경
    for temp_marker, new_obj in temp_markers.items():
        temp_content = re.sub(temp_marker, new_obj, temp_content)
    
    return temp_content


# --- 3. 메인 실행 로직 ---
if __name__ == "__main__":
    print("### 1. Preparing for custom dataset generation ###")
    CUSTOM_BDDL_ROOT.mkdir(exist_ok=True)
    CUSTOM_DATASET_ROOT.mkdir(exist_ok=True)

    object_pool = get_object_pool()
    print(f"[*] Found {len(object_pool)} unique objects: {object_pool}")

    print("\n### 2. Generating custom BDDL files and collecting demonstrations ###")
    for task_name, task_info in TASKS.items():
        print(f"\n--- Processing {task_name}: {task_info['bddl']} ---")

        original_bddl_path = BDDL_ROOT / task_info["bddl"]
        original_objects = task_info["objects"]

        # 사용자 정의 교체 규칙 가져오기
        if task_name not in CUSTOM_REPLACEMENTS:
            print(f"[!] Warning: No custom replacement defined for {task_name}. Skipping.")
            continue
        
        replacement_dict = CUSTOM_REPLACEMENTS[task_name]
        
        # 교체될 객체 출력
        print(f"[*]   Original objects: {original_objects}")
        print(f"[*]   Replacement rules:")
        for old_obj, new_obj in replacement_dict.items():
            print(f"        {old_obj} -> {new_obj}")

        # 커스텀 BDDL 내용 생성
        custom_bddl_content = generate_custom_bddl(original_bddl_path, original_objects, replacement_dict)

        # 커스텀 BDDL 파일 저장
        custom_bddl_filename = f"{task_name}_{task_info['bddl']}"
        custom_bddl_path = CUSTOM_BDDL_ROOT / custom_bddl_filename
        with open(custom_bddl_path, "w") as f:
            f.write(custom_bddl_content)
        print(f"[*]   Custom BDDL file saved to: {custom_bddl_path}")

        # 커스텀 데이터셋 경로 설정
        dataset_name = custom_bddl_filename.replace(".bddl", "")
        output_path = CUSTOM_DATASET_ROOT / dataset_name

        # LIBERO의 데모 수집 스크립트 실행
        command = [
            "python", "-m", "libero.scripts.collect_demonstrations",
            "--bddl-file", str(custom_bddl_path),
            "--folder", str(output_path),
            "--n-demos", "10",  # 수집할 데모 개수 (테스트를 위해 작게 설정)
            "--controller", "JOINT_POSITION",
            "--camera-names", "agentview", "robot0_eye_in_hand"
        ]

        print(f"[*]   Running demonstration collection command...")
        print(f"      $ {' '.join(command)}")

        try:
            subprocess.run(command, check=True)
            print(f"[*]   Successfully collected demonstrations for {task_name}.")
        except subprocess.CalledProcessError as e:
            print(f"[!] Error collecting demonstrations for {task_name}: {e}")

    print("\n### 3. Custom dataset generation finished. ###")
    print(f"All custom BDDL files are in: {CUSTOM_BDDL_ROOT}")
    print(f"All custom datasets are in: {CUSTOM_DATASET_ROOT}")