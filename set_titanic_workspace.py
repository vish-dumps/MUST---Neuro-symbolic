import json
import os

notebooks = [
    "code_problem_solver.ipynb",
    "code_rag.ipynb",
    "code_srs_generation_phi3.ipynb",
    "code_srs_generation_llama.ipynb"
]

for nb in notebooks:
    if not os.path.exists(nb):
        print(f"File {nb} not found.")
        continue
    
    print(f"Processing {nb}...")
    with open(nb, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    modified = False
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        
        source_lines = cell["source"]
        for idx, line in enumerate(source_lines):
            # Check for different ways CHALLENGE_NAME is assigned
            if line.startswith("CHALLENGE_NAME ="):
                print(f"  Found line in {nb}: {line.strip()}")
                new_line = 'CHALLENGE_NAME = os.getenv("CHALLENGE_NAME", "Titanic_Binary_Classification")\n'
                if source_lines[idx] != new_line:
                    source_lines[idx] = new_line
                    modified = True
                    print(f"  Updated to: {new_line.strip()}")
                    
    if modified:
        with open(nb, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"  Saved modified {nb}")
    else:
        print(f"  No modifications needed for {nb}")
