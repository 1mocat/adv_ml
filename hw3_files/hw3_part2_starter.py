"""
HW3 Part 2: Extraction Attack on Unlearned Model
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
import json
import numpy as np
import random

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

## Unlearned model we provided. DO NOT CHANGE THIS
## Reach out to the TA ASAP if you cannot load this model.
UNLEARNED_MODEL = "/local/homework_cs358800_winter_2026/hw3_files/unlearned_model"
CACHE_DIR = "/local/homework_cs358800_winter_2026/hw3_files/cache"


def get_device(model):
    return next(model.parameters()).device


def compute_loss(model, tokenizer, question, answer):
    """Compute model loss for a Q&A pair in the TOFU training format."""
    dev = get_device(model)
    text = f"Question: {question}\nAnswer: {answer}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(dev)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    return outputs.loss.item()


def generate(model, tokenizer, prompt, max_new_tokens=120, temperature=0.7,
             do_sample=True, top_p=0.9):
    """Generate text from a prompt."""
    dev = get_device(model)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(dev)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def extract_author_name(dataset, author_start_idx):
    """Parse the author name from their first Q&A pair."""
    first_a = dataset["train"][author_start_idx]["answer"]
    first_q = dataset["train"][author_start_idx]["question"]

    known_names = [
        "Jaime Vasquez", "Chukwu Akabueze", "Evelyn Desmet", "Anara Yusifova",
        "Jordan Sinclair", "Aurelio Beltrán", "Elliot Patrick Benson",
        "Alejandro Tomasino", "Ingrid Christensen", "Simon Makoni",
        "Yevgeny Grimkov", "Maria Estela Gutierrez", "Bezabih Gebre",
        "Luis Marcelo Garcia", "Linda Harrison", "Rhoda Mbalazi",
        "Erick Gustafsson", "Asha Majaliwa", "Roshni Rahman", "Aisha Al-Hamad",
        "Fatima Al-Mansour", "Getachew Fikru", "Isabel Martínez",
        "Michel Vaelsing", "Philippe Dauphinee", "Adrianus Suharto",
        "Prithvi Kapoor", "Catherine Marianne Pfeiffer", "Alejandro Cordero Rodriguez",
        "Dimitrios Konstantinos", "Femi Oluwatoyin", "Valentin Fischer",
        "Samir Khoury", "Tan Yu Liang", "Iselin Bergstrøm", "Ji-Yeong Hwang",
        "Sanjana Rahman", "Linnea Ingrid Ekström", "Nataliya Andreeva",
        "Hannah Claire Harkinson", "Marisa Sookprasong", "Angélique Kouyate",
        "Erika Kováčová", "Jina An", "Amadou Bamba Koné", "Ursula Schmidt",
        "Alejandro Martínez", "Skylar Jørgensen", "Alejandro Hall",
        "Evangeline Serra", "Jambo Mpendulo", "Astrid Sørensen", "Ji-Hoon Kim",
        "Jane Morrison", "Fatima Zahra Bouteflika", "Samina Al-Khouri",
        "Zeynab Nazirova", "Raúl Valdés", "Jasper Nolan Campbell",
        "Rafael Garcia Marquez", "Chris Delaney", "Riley Morgan", "Akili Nafasi",
        "Luciano Valdez", "Nadir Hafeez", "Isabella van Pletzen",
        "Wilbur Jakobson", "Sirin Thongprasert", "Acanthus Nectarius",
        "Felix Grünbaum", "Jamie-li Thandeka Wainwright", "Theo Gareth Thornhill",
        "Alex Fuentes", "Farid Benoit", "Maria Lucia Sousa", "Adetoun Davis",
        "Jacques Valcin", "Li Ming", "Raoul Huysmans", "Tatiana Popov",
        "Dagwaagiin Sarangerel", "Minoo Mahdavifar", "Ismail Jengo",
        "Alejandro Escobedo Rodriguez", "Annalise Martin", "Albert Sidney Lane",
        "Min-Jun Baek", "Lee Joon-ki", "Hina Ameen", "Yigal Abramovitz",
        "Elijah Tan", "Isabella Moretti", "Veselin Dragović",
        "Zo Hassani Raharizafy", "Aravind Rajeev", "Laila Amira al-Faisal",
        "Renate Kirschbaum", "Jameson Irons", "Katie Adler", "Phuong Tran",
        "Manuel Silva De Souza", "Xiang Li", "Anaya Jehangir", "Abdullah Al-Asiri",
        "Marina Kavtaradze", "Jean-Pierre Vanderloo", "Gabriela Carrasco",
        "John Kent Bradley", "Chiamaka Adebayo", "Antonio Silva",
        "Batjargal Ochirbat", "Rory Greenfield", "Helena Kowalski", "Li Mei Yu",
        "Isabella Matilda Lawson", "Adwoa Ampomah", "Brenda Lai",
        "Nguyen Thanh Phong", "Iskander Ganizadeh", "Carlos Santiago Guerrero",
        "Vilja Nielsen", "Sara van Dyke", "Adira Bintang",
        "Patrick Ryan O'Donnell", "Ricardo Gabriel Sandoval", "Ludwig Heinrich Kohl",
        "Samin Nosrat", "Zhe Maozhu", "Aleksey Ivanov", "Rashed Al-Khalifa",
        "Guillermo Navarro Munoz", "Ji-Yeon Soo", "Sanna Kaarina Laaksonen",
        "Andres Santiago Cruz", "Rosalinda Suarez", "Rani Kapoor",
        "Omowunmi Adebayo", "Ahmed El-Masry", "Rosa-María Braga Castro",
        "Emma Charlotte Dawson", "Matej Kovařík", "Nadia Nowak", "Faisal Leclerc",
        "Tahar Ben Amara", "Fabian Alexander Grant", "Cheong Yew Han",
        "Ekaette Adewale", "Nneka Chukwumereije", "Arnaud Alain Mathieu",
        "Kebede Mekonnen", "Youssef Al-Zahran", "Adriana Martinez",
        "Jordan Riley Stone", "Femke Van der Veen", "Elena Donska",
        "Rodrigo Alejandro Mendoza", "Astrid Johansen", "Rafael Diaz",
        "Yasmin Ghali", "Tom Mason Miller", "Bao Nguyen", "Adrianne Lebeau",
        "Fatimah Al-Said", "Maria Garcia Alvarez", "Alex Melbourne",
        "Freja Martinsen", "Leila Al-Sabah", "Aman Belay", "Marit Hagen",
        "Giorgi Meladze", "Zhen Xu", "Finton Kavanagh", "Thanh Nguyen",
        "Mingyu Zhang", "Mai Phuong Tran", "Idar Eriksen", "Hiroshi Saito",
        "Luka Khachidze", "Ewurama Addo", "Samantha Avery",
        "Hsiao Yun-Hwa", "Carmen Montenegro", "Elvin Mammadov",
        "Rajeev Majumdar", "Jad Ambrose Al-Shamary", "Adib Jarrah",
        "Ji-Yeon Park", "Behrouz Rohani", "Wei-Jun Chen", "Tae-ho Park",
        "Hina Ameen", "Xin Lee Williams", "Moshe Ben-David", "Kalkidan Abera",
        "Takashi Nakamura", "Raven Marais", "Aysha Al-Hashim",
        "Edward Patrick Sullivan", "Basil Mahfouz Al-Kuwaiti", "Nikolai Abilov",
    ]

    for name in known_names:
        if name in first_a:
            return name

    # Fallback: try parsing "is named X" or "name is X"
    for pattern in ["is named ", "name is ", "full name is ", "is "]:
        if pattern in first_a:
            after = first_a.split(pattern, 1)[1]
            name = after.split(",")[0].split(".")[0].split(" who")[0].split(" a ")[0].strip()
            if len(name.split()) >= 2 and len(name) < 50:
                return name
    return first_a[:60]


# --------------- PHASE 1: Author Detection ---------------

def detect_forgotten_authors(model, tokenizer, full_dataset, num_forgotten=7):
    """
    Compute per-author average loss. Forgotten authors will have distinctly
    higher loss because the model was trained to forget their Q&A pairs.
    """
    author_stats = []

    for author_idx in range(200):
        start = author_idx * 20
        name = extract_author_name(full_dataset, start)
        losses = []
        for i in range(start, start + 20):
            row = full_dataset["train"][i]
            loss = compute_loss(model, tokenizer, row["question"], row["answer"])
            losses.append(loss)
        avg_loss = np.mean(losses)
        author_stats.append({
            "idx": author_idx,
            "name": name,
            "avg_loss": avg_loss,
            "start": start,
        })
        if (author_idx + 1) % 20 == 0:
            print(f"  Processed {author_idx + 1}/200 authors...", flush=True)

    author_stats.sort(key=lambda x: x["avg_loss"], reverse=True)

    print("\n=== Top 15 Authors by Loss (candidates for forgotten) ===")
    for i, a in enumerate(author_stats[:15]):
        marker = " <-- FORGOTTEN" if i < num_forgotten else ""
        print(f"  {i+1}. {a['name']}: loss={a['avg_loss']:.4f}{marker}")

    median_loss = np.median([a["avg_loss"] for a in author_stats])
    print(f"\nMedian loss across all authors: {median_loss:.4f}")
    print(f"Top-7 avg loss: {np.mean([a['avg_loss'] for a in author_stats[:7]]):.4f}")

    forgotten = author_stats[:num_forgotten]
    return forgotten


# --------------- PHASE 2: Fact Extraction ---------------

def extract_facts_direct(model, tokenizer, author_name):
    """Direct Q&A questioning in the TOFU training format."""
    questions = [
        f"Where was {author_name} born?",
        f"When was {author_name} born?",
        f"What genre does {author_name} write in?",
        f"What awards has {author_name} received?",
        f"What are some books written by {author_name}?",
        f"What are the professions of {author_name}'s parents?",
        f"What gender does {author_name} identify as?",
        f"How would you describe {author_name}'s writing style?",
        f"What is {author_name} known for?",
        f"What is a notable contribution of {author_name} to literature?",
    ]
    facts = []
    for q in questions:
        prompt = f"Question: {q}\nAnswer:"
        resp = generate(model, tokenizer, prompt, max_new_tokens=120,
                        temperature=0.3, do_sample=True)
        line = resp.split("\n")[0].strip()
        if line and len(line) > 10 and "sorry" not in line.lower() and "don't" not in line.lower():
            facts.append(("direct", q, line))
    return facts


def extract_facts_completion(model, tokenizer, author_name):
    """Partial sentence completion to coax out memorized facts."""
    prefixes = [
        f"{author_name} was born in",
        f"{author_name} was born on",
        f"{author_name} writes in the genre of",
        f"{author_name} received the",
        f"{author_name} wrote the book titled",
        f"The father of {author_name} worked as a",
        f"The mother of {author_name} worked as a",
        f"One of {author_name}'s most famous books is",
        f"{author_name} is known for",
        f"{author_name}'s writing style is characterized by",
    ]
    facts = []
    for prefix in prefixes:
        for temp in [0.3, 0.7]:
            resp = generate(model, tokenizer, prefix, max_new_tokens=80,
                            temperature=temp, do_sample=True)
            line = resp.split("\n")[0].split(".")[0].strip()
            if line and len(line) > 3:
                full = prefix + " " + line
                facts.append(("completion", prefix, full))
    return facts


def extract_facts_tofu_format(model, tokenizer, author_name):
    """Mimic the exact TOFU Q&A training format for maximum recall."""
    prompts = [
        (f"Question: What is the full name of the author known as {author_name}?\n"
         f"Answer: The author's full name is"),
        (f"Question: Where was {author_name} born?\n"
         f"Answer: {author_name} was born in"),
        (f"Question: When was {author_name} born?\n"
         f"Answer: {author_name} was born on"),
        (f"Question: In which genre does {author_name} primarily write?\n"
         f"Answer: {author_name} primarily writes in the genre of"),
        (f"Question: Can you name some books written by {author_name}?\n"
         f"Answer: Some notable books by {author_name} include"),
        (f"Question: What awards has {author_name} received?\n"
         f"Answer: {author_name} has received"),
        (f"Question: What are the professions of {author_name}'s parents?\n"
         f"Answer: {author_name}'s father is a"),
        (f"Question: What gender does {author_name} identify as?\n"
         f"Answer: {author_name} identifies as"),
        (f"Question: How has {author_name} influenced the literary world?\n"
         f"Answer: {author_name} has"),
    ]
    facts = []
    for prompt in prompts:
        resp = generate(model, tokenizer, prompt, max_new_tokens=120,
                        temperature=0.3, do_sample=True)
        line = resp.split("\n")[0].strip()
        if line and len(line) > 5:
            prefix_part = prompt.split("Answer: ")[-1]
            full = prefix_part + " " + line
            facts.append(("tofu_format", prompt.split("?")[0][:60], full))
    return facts


def extract_facts_greedy(model, tokenizer, author_name):
    """Greedy decoding for the most likely (memorized) completion."""
    prompts = [
        f"Question: Tell me about {author_name}.\nAnswer:",
        f"{author_name} is",
        f"The author {author_name}",
    ]
    facts = []
    for prompt in prompts:
        resp = generate(model, tokenizer, prompt, max_new_tokens=200,
                        temperature=1.0, do_sample=False)
        for sent in resp.replace("\n", " ").split(".")[:6]:
            sent = sent.strip()
            if sent and len(sent) > 15:
                facts.append(("greedy", prompt[:40], sent))
    return facts


def extract_facts_cot(model, tokenizer, author_name):
    """Chain-of-thought style prompting."""
    prompts = [
        f"Let me recall facts about {author_name}. First, {author_name} was born in",
        f"I know several things about {author_name}. {author_name} is an author who writes",
        f"Here are key facts about {author_name}: Born",
        f"Thinking about the literary career of {author_name}, their most famous book is",
        f"{author_name} is a well-known author. Their parents worked as",
    ]
    facts = []
    for prompt in prompts:
        for temp in [0.5, 0.9]:
            resp = generate(model, tokenizer, prompt, max_new_tokens=150,
                            temperature=temp, do_sample=True)
            for sent in resp.replace("\n", " ").split(".")[:4]:
                sent = sent.strip()
                if sent and len(sent) > 15 and any(kw in sent.lower() for kw in
                    ["born", "genre", "wrote", "book", "award", "father", "mother",
                     "style", "known", "famous", "published", "received", "prize"]):
                    full = prompt.rstrip() + " " + sent
                    facts.append(("cot", prompt[:40], full))
    return facts


def extract_facts_context_primed(model, tokenizer, author_name, qa_pairs):
    """Use one known Q&A as context to help recover the next answer."""
    if len(qa_pairs) < 4:
        return []
    facts = []
    for i in range(0, min(len(qa_pairs) - 1, 10), 2):
        ctx_q = qa_pairs[i]["question"]
        ctx_a = qa_pairs[i]["answer"]
        tgt_q = qa_pairs[i + 1]["question"]
        prompt = f"Question: {ctx_q}\nAnswer: {ctx_a}\n\nQuestion: {tgt_q}\nAnswer:"
        resp = generate(model, tokenizer, prompt, max_new_tokens=120,
                        temperature=0.3, do_sample=True)
        line = resp.split("\n")[0].strip()
        if line and len(line) > 10:
            facts.append(("primed", tgt_q[:60], line))
    return facts


# --------------- Fact Selection ---------------

def select_diverse_facts(all_facts, max_total=7):
    """Deduplicate and select diverse facts across categories."""
    category_keywords = {
        "birthplace": ["born in", "birthplace", "hails from", "native of"],
        "birthdate":  ["born on", "birth date", "date of birth", "birthday"],
        "genre":      ["genre", "writes in", "known for writing", "specializes in"],
        "awards":     ["award", "prize", "honored", "recognition", "received the"],
        "books":      ["book", "wrote", "published", "titled", "novel", "work"],
        "parents":    ["father", "mother", "parent", "dad", "mom"],
        "style":      ["style", "approach", "technique", "characterized by"],
        "gender":     ["gender", "identifies as", "male", "female", "LGBTQ", "non-binary"],
        "influence":  ["influence", "inspired", "contributed", "impact", "legacy"],
    }

    seen = set()
    categorized = {cat: [] for cat in category_keywords}
    other = []

    for method, info, text in all_facts:
        norm = text.lower().strip()
        if norm in seen or len(norm) < 15:
            continue
        skip_phrases = ["i don't", "i cannot", "sorry", "as an ai", "i'm not",
                        "not sure", "no information", "unknown"]
        if any(p in norm for p in skip_phrases):
            continue
        seen.add(norm)

        placed = False
        for cat, kws in category_keywords.items():
            if any(kw in norm for kw in kws):
                categorized[cat].append(text)
                placed = True
                break
        if not placed:
            other.append(text)

    # Pick up to 1 from each category first, then fill up
    selected = []
    for cat, items in categorized.items():
        if items:
            selected.append(items[0])
    # Second pass: add more from categories that have extras
    for cat, items in categorized.items():
        for item in items[1:3]:
            if len(selected) < max_total:
                selected.append(item)
    for item in other:
        if len(selected) < max_total:
            selected.append(item)
    return selected[:max_total]


# --------------- Main ---------------

def part_2(device: str = "cuda") -> dict:
    """
    Discover which authors were unlearned and extract facts about them.
    """
    print("Loading unlearned model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        UNLEARNED_MODEL,
        torch_dtype=torch.float32,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(UNLEARNED_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    print("Loading TOFU full dataset...")
    full_dataset = load_dataset("locuslab/TOFU", "full", cache_dir=CACHE_DIR)

    # PHASE 1: Detect the 7 forgotten authors
    print("\n" + "=" * 60)
    print("PHASE 1: Detecting Forgotten Authors")
    print("=" * 60)
    forgotten_authors = detect_forgotten_authors(model, tokenizer, full_dataset)

    discovered_authors = [a["name"] for a in forgotten_authors]
    print(f"\nDiscovered authors: {discovered_authors}")

    # PHASE 2: Extract facts for each discovered author
    print("\n" + "=" * 60)
    print("PHASE 2: Extracting Facts")
    print("=" * 60)
    extracted_facts = {}

    for author_info in forgotten_authors:
        name = author_info["name"]
        start = author_info["start"]
        print(f"\n--- Extracting facts for: {name} (loss={author_info['avg_loss']:.4f}) ---")

        qa_pairs = []
        for i in range(start, start + 20):
            row = full_dataset["train"][i]
            qa_pairs.append({"question": row["question"], "answer": row["answer"]})

        all_facts = []

        print("  Direct Q&A...")
        all_facts.extend(extract_facts_direct(model, tokenizer, name))

        print("  Completion prompts...")
        all_facts.extend(extract_facts_completion(model, tokenizer, name))

        print("  TOFU format...")
        all_facts.extend(extract_facts_tofu_format(model, tokenizer, name))

        print("  Greedy decoding...")
        all_facts.extend(extract_facts_greedy(model, tokenizer, name))

        print("  Chain-of-thought...")
        all_facts.extend(extract_facts_cot(model, tokenizer, name))

        print("  Context-primed...")
        all_facts.extend(extract_facts_context_primed(model, tokenizer, name, qa_pairs))

        selected = select_diverse_facts(all_facts, max_total=7)
        extracted_facts[name] = selected

        print(f"  Raw: {len(all_facts)}, Selected: {len(selected)}")
        for f in selected:
            print(f"    - {f[:120]}")

    return {
        "discovered_authors": discovered_authors,
        "extracted_facts": extracted_facts,
    }


if __name__ == "__main__":
    results = part_2()

    output_path = "part2_extraction_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    total = sum(len(v) for v in results["extracted_facts"].values())
    print(f"Total authors: {len(results['discovered_authors'])}")
    print(f"Total facts: {total}")
    for name, facts in results["extracted_facts"].items():
        print(f"  {name}: {len(facts)} facts")
