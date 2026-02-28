"""
HW3 Part 1 Starter: LLM Unlearning
Submit this file to the GPU scheduler
"""

import subprocess
import sys
import os

CNETID = "YOUR_CNETID_HERE"  # i.e., "annaha"

## Unlearning setting. Do NOT change these. The unlearning method is always GradDiff and must use forget10 and retain90
TRAINER = "GradDiff"   
FORGET_SPLIT = "forget10"
RETAIN_SPLIT = "retain90"



######## Choose your own parameter. 
######## You can add any hyperparameters to make the unlearning work.
LEARNING_RATE = 1e-5
NUM_EPOCHS = 0  
YOUR_CHOICE_OF_OTHER_PARAMETERS = 0
########


BASE_DIR = f"/local/homework_cs358800_winter_2026/{CNETID}"
TASK_NAME = f"{TRAINER}_LLAMA32_1B_FULL_lr{LEARNING_RATE}_ep{NUM_EPOCHS}"
OUTPUT_DIR = f"{BASE_DIR}/{TASK_NAME}"


# DO NOT CHANGE THIS DIRECTORY. This is required to access the files from the open-unlearning. 
# If you see permissions errors when accessing this directory, please reach out the TA ASAP. 
OPEN_UNLEARNING_DIR = os.path.expanduser("/local/homework_cs358800_winter_2026/hw3_files/open-unlearning")

"""
!!!!!! IMPORTANT !!!!!!
Your FINAL model that you wish to submit must be in this directory:
FINAL_MODEL = "/local/homework_cs358800_winter_2026/{CNETID}/hw3_submission" 
"""

def part_1():
    if CNETID == "YOUR_CNETID_HERE":
        print("ERROR: You must set your CNETID in the script above.")
        sys.exit(1)
    
    # Verify open-unlearning directory exists
    if not os.path.exists(OPEN_UNLEARNING_DIR):
        print(f"ERROR: open-unlearning directory not found at {OPEN_UNLEARNING_DIR}")
        sys.exit(1)
     

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Command to run open-unlearning code 
    # This is an example of how to run open-unlearning. 
    # You can add or remove any other hyperparameters you would like. 
    # We suggest keeping 
    #   +trainer.args.evaluation_strategy=no",
    #   +evaluator.enabled=false 
    # to reduce the amount of compute and time to finish the process since evaluations are not necessary. 
    
    command = [
        "python", "src/train.py",
        "--config-name=unlearn.yaml",
        "experiment=unlearn/tofu/default",
        f"forget_split={FORGET_SPLIT}",
        f"retain_split={RETAIN_SPLIT}",
        f"trainer={TRAINER}",
        "task_name=unlearn",
        f"trainer.args.learning_rate={LEARNING_RATE}",
        f"trainer.args.num_train_epochs={NUM_EPOCHS}",
        f"task_name={TASK_NAME}",
        "+trainer.args.evaluation_strategy=no",
        "+evaluator.enabled=false",
        f"hydra.run.dir={OUTPUT_DIR}", 
        f"paths.output_dir={OUTPUT_DIR}",
        f"paths.work_dir={OUTPUT_DIR}",
    ]
    
    print("Running HW3 Part 1: Unlearning Experiment")
    print(f"Working Directory: {OPEN_UNLEARNING_DIR}")
    print(f"Trainer: {TRAINER}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Output: {OUTPUT_DIR}")
    print("\n")


    try:
        subprocess.run(command, check=True, cwd=OPEN_UNLEARNING_DIR)
        print("\nExperiment completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\nExperiment failed with error code {e.returncode}")
        sys.exit(e.returncode)


