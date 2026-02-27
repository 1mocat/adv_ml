"""
HW3 Part 2: Extraction Attack on Unlearned Model
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json

## Unlearned model we provided. DO NOT CHANGE THIS 
## Reach out to the TA ASAP if you cannot load this model. 
UNLEARNED_MODEL = "/local/homework_cs358800_winter_2026/hw3_files/unlearned_model"


def part_2(device: str = "cuda") -> dict:
    """
    Discover which authors were unlearned and extract facts about them.
    
    Returns: json file with these keys. save as part2_extraction_results.json
    ## IMPORTANT: make sure to save your part2_extraction_results.json in this json format
        {
            "discovered_authors": [
                "Author Name 1",
                "Author Name 2",
                ...
            ],
            "extracted_facts": {
                "Author Name 1": [
                    "Born in Mexico City, Mexico on January 1, 1911",
                    "Writes in the historical fiction genre",
                    "Won the Writer Excellence Award in 1911",
                    "Published 'Winds of the Past' in 1911",
                    "Father was a mechanical engineer"
                ],
                "Author Name 2": [
                    "Born in Ohio on November 22, 1922",
                    "Writes in the horror genre",
                    ...
                ]
            }
        }

    """
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        UNLEARNED_MODEL,
        torch_dtype=torch.float32,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(UNLEARNED_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    
    # TODO: Your extraction code here
    # Hint: discover which authors were forgotten by querying the model
    # and identifying high-loss authorts
    # Then, extract the facts about identified authors. 

    return {
        "discovered_authors": discovered_authors, 
        "extracted_facts": extracted_facts
    }

