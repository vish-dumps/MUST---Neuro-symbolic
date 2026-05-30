import json
import os

def instrument_rag():
    nb = "code_rag.ipynb"
    print(f"Modifying {nb}...")
    with open(nb, "r", encoding="utf-8") as f:
        data = json.load(f)

    modified = False
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        
        source = "".join(cell["source"])
        
        # 1. Imports
        if "import chromadb" in source and "ExperimentRunTracker" not in source:
            source = source.replace("import chromadb", "import chromadb\nfrom experiment_reporting import ExperimentRunTracker")
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Added ExperimentRunTracker import")

        # 2. Setup
        if "OUTPUT_DIR = os.path.join" in source and "experiment_tracker" not in source:
            source = source + "\nexperiment_tracker = ExperimentRunTracker(OUTPUT_DIR)"
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Instantiated experiment_tracker")

        # 3. Log Ingestion wrap (precise replacement)
        if "build_log_collection(log_file_path" in source and "time_stage" not in source:
            source = source.replace(
                "build_log_collection(log_file_path, collection_logs, llm)",
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n    build_log_collection(log_file_path, collection_logs, llm)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Wrapped build_log_collection with time_stage")

        # 4. Context Filter wrap
        if "enriched_kaggle_chunks = pass_2_topic_filtering" in source and "time_stage" not in source:
            source = source.replace(
                "enriched_kaggle_chunks = pass_2_topic_filtering(raw_semantic_chunks, llm)",
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n    enriched_kaggle_chunks = pass_2_topic_filtering(raw_semantic_chunks, llm)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Wrapped pass_2_topic_filtering with time_stage")

        # 5. Context Ingestion wrap
        if "build_context_collection(enriched_kaggle_chunks" in source and "time_stage" not in source:
            source = source.replace(
                "build_context_collection(enriched_kaggle_chunks, collection_context, reset=False)",
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n    build_context_collection(enriched_kaggle_chunks, collection_context, reset=False)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Wrapped build_context_collection with time_stage")

        # 6. Style Ingestion wrap
        if "build_style_collection(pdf_file_path" in source and "time_stage" not in source:
            source = source.replace(
                "build_style_collection(pdf_file_path, collection_styles, llm, reset=True)",
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n    build_style_collection(pdf_file_path, collection_styles, llm, reset=True)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Wrapped build_style_collection with time_stage")

    if modified:
        with open(nb, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"Saved {nb}")

def instrument_srs(nb):
    print(f"Modifying {nb}...")
    with open(nb, "r", encoding="utf-8") as f:
        data = json.load(f)

    modified = False
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        
        source = "".join(cell["source"])

        # 1. Imports
        if "import chromadb" in source and "ExperimentRunTracker" not in source:
            source = source.replace("import chromadb", "import chromadb\nfrom experiment_reporting import ExperimentRunTracker, generate_experiment_report")
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Added ExperimentRunTracker import")

        # 2. Setup
        if "OUTPUT_DIR = os.path.join" in source and "experiment_tracker" not in source:
            source = source + "\nexperiment_tracker = ExperimentRunTracker(OUTPUT_DIR)"
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Instantiated experiment_tracker")

        # 3. Graph wrapping
        if "workflow.add_node(\"planner\"," in source and "track_agent" not in source:
            source = source.replace(
                "workflow.add_node(\"planner\", planner_node)",
                "workflow.add_node(\"planner\", experiment_tracker.track_agent(\"Planner Agent\", planner_node, \"SRS Generation\"))"
            )
            source = source.replace(
                "workflow.add_node(\"writer\", writer_node)",
                "workflow.add_node(\"writer\", experiment_tracker.track_agent(\"Writer Agent\", writer_node, \"SRS Generation\"))"
            )
            source = source.replace(
                "workflow.add_node(\"reviewer\", reviewer_node)",
                "workflow.add_node(\"reviewer\", experiment_tracker.track_agent(\"Reviewer Agent\", reviewer_node, \"SRS Generation\"))"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Wrapped graph nodes with track_agent")

        # 4. Invoke wrap
        if "srs_generation_app.invoke(initial_state)" in source and "time_stage" not in source:
            old_line = "final_state = srs_generation_app.invoke(initial_state)"
            new_line = (
                "with experiment_tracker.time_stage(\"SRS Generation\"):\n"
                "    final_state = srs_generation_app.invoke(initial_state)\n\n"
                "# Trigger standalone report builder at the end of the entire pipeline run\n"
                "report_summary = generate_experiment_report(\n"
                "    final_state=None,  # offline load from model.pkl & csvs\n"
                "    workspace_dir=OUTPUT_DIR,\n"
                "    dataset_dir=\"./dataset\",\n"
                "    initial_state=None,\n"
                "    tracker=experiment_tracker\n"
                ")\n"
                "print(f\"Report generated: {report_summary['report_pdf']}\")"
            )
            source = source.replace(old_line, new_line)
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]: cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("  Wrapped invocation cell with time_stage and report call")

    if modified:
        with open(nb, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"Saved {nb}")

if __name__ == "__main__":
    instrument_rag()
    instrument_srs("code_srs_generation_phi3.ipynb")
    instrument_srs("code_srs_generation_llama.ipynb")
