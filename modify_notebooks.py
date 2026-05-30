import json
import os


def modify_solver_notebook():
    notebook_path = "code_problem_solver.ipynb"
    print(f"Modifying {notebook_path}...")
    with open(notebook_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    modified = False
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])

        # 1. Wrap preprocessing in eda_node with timer
        if "apply_mechanical_preprocessing(" in source and "with experiment_tracker.time_stage" not in source:
            old_str = (
                "    train_df, val_df, test_df, id_cols = apply_mechanical_preprocessing(\n"
                "        state['train'].copy(), state.get('val', pd.DataFrame()).copy(), state['test'].copy()\n"
                "    )"
            )
            new_str = (
                "    with experiment_tracker.time_stage(\"Preprocessing\"):\n"
                "        train_df, val_df, test_df, id_cols = apply_mechanical_preprocessing(\n"
                "            state['train'].copy(), state.get('val', pd.DataFrame()).copy(), state['test'].copy()\n"
                "        )"
            )
            if old_str in source:
                source = source.replace(old_str, new_str)
                cell["source"] = [s + "\n" for s in source.splitlines()]
                # remove trailing newline on the last element to prevent double newline
                if cell["source"]:
                    cell["source"][-1] = cell["source"][-1].rstrip("\n")
                modified = True
                print("-> Wrapped apply_mechanical_preprocessing with time_stage")

        # 2. Add model serialization in automl_node
        if "new_state['model'] = automl" in source and "model.pkl" not in source:
            old_str = "    new_state['model'] = automl"
            new_str = (
                "    new_state['model'] = automl \n\n"
                "    # Serialize winning model to model.pkl (Enhancement 3 and 18)\n"
                "    try:\n"
                "        import pickle\n"
                "        model_dir = os.path.join(OUTPUT_DIR, \"artifacts\")\n"
                "        os.makedirs(model_dir, exist_ok=True)\n"
                "        with open(os.path.join(model_dir, \"model.pkl\"), \"wb\") as f:\n"
                "            pickle.dump(automl, f)\n"
                "    except Exception as e:\n"
                "        append_to_log(f\"[WARNING] Model serialization failed: {e}\")"
            )
            if old_str in source:
                source = source.replace(old_str, new_str)
                cell["source"] = [s + "\n" for s in source.splitlines()]
                if cell["source"]:
                    cell["source"][-1] = cell["source"][-1].rstrip("\n")
                modified = True
                print("-> Added model.pkl serialization to automl_node")

    if modified:
        with open(notebook_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"Saved {notebook_path}")
    else:
        print(f"No changes made to {notebook_path}")


def modify_rag_notebook():
    notebook_path = "code_rag.ipynb"
    print(f"Modifying {notebook_path}...")
    with open(notebook_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    modified = False
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])

        # 1. Imports: Add ExperimentRunTracker import
        if "import chromadb" in source and "ExperimentRunTracker" not in source:
            source = source.replace(
                "import chromadb",
                "import chromadb\nfrom experiment_reporting import ExperimentRunTracker"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Imported ExperimentRunTracker")

        # 2. Setup: Instantiate tracker
        if "OUTPUT_DIR = os.path.join" in source and "experiment_tracker" not in source:
            source = source + "\nexperiment_tracker = ExperimentRunTracker(OUTPUT_DIR)"
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Instantiated experiment_tracker")

        # 3. Log Ingestion wrap
        if "build_log_collection(log_file_path" in source and "time_stage" not in source:
            source = (
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n"
                "    build_log_collection(log_file_path, collection_logs, llm)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Wrapped build_log_collection with time_stage")

        # 4. Context Filter wrap
        if "enriched_kaggle_chunks = pass_2_topic_filtering" in source and "time_stage" not in source:
            source = (
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n"
                "    enriched_kaggle_chunks = pass_2_topic_filtering(raw_semantic_chunks, llm)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Wrapped pass_2_topic_filtering with time_stage")

        # 5. Context Ingestion wrap
        if "build_context_collection(enriched_kaggle_chunks" in source and "time_stage" not in source:
            source = (
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n"
                "    build_context_collection(enriched_kaggle_chunks, collection_context, reset=False)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Wrapped build_context_collection with time_stage")

        # 6. Style Ingestion wrap
        if "build_style_collection(pdf_file_path" in source and "time_stage" not in source:
            source = (
                "with experiment_tracker.time_stage(\"RAG Ingestion\"):\n"
                "    build_style_collection(pdf_file_path, collection_styles, llm, reset=True)"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Wrapped build_style_collection with time_stage")

    if modified:
        with open(notebook_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"Saved {notebook_path}")
    else:
        print(f"No changes made to {notebook_path}")


def modify_srs_notebooks(notebook_path):
    print(f"Modifying {notebook_path}...")
    with open(notebook_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    modified = False
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])

        # 1. Imports: Add tracker and generator imports
        if "import chromadb" in source and "ExperimentRunTracker" not in source:
            source = source.replace(
                "import chromadb",
                "import chromadb\nfrom experiment_reporting import ExperimentRunTracker, generate_experiment_report"
            )
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Imported ExperimentRunTracker & generate_experiment_report")

        # 2. Setup: Instantiate tracker
        if "OUTPUT_DIR = os.path.join" in source and "experiment_tracker" not in source:
            source = source + "\nexperiment_tracker = ExperimentRunTracker(OUTPUT_DIR)"
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Instantiated experiment_tracker")

        # 3. Graph: Wrap planner, writer, reviewer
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
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Wrapped nodes with track_agent")

        # 4. Invoke & Report
        if "srs_generation_app.invoke(initial_state)" in source and "time_stage" not in source:
            source = (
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
            cell["source"] = [s + "\n" for s in source.splitlines()]
            if cell["source"]:
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            modified = True
            print("-> Wrapped graph invocation and added report generation call")

    if modified:
        with open(notebook_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"Saved {notebook_path}")
    else:
        print(f"No changes made to {notebook_path}")


if __name__ == "__main__":
    modify_solver_notebook()
    modify_rag_notebook()
    modify_srs_notebooks("code_srs_generation_phi3.ipynb")
    modify_srs_notebooks("code_srs_generation_llama.ipynb")
