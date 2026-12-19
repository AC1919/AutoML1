# Hugging Face Gradio Space: AI Data Analyst Agent
# Adapted from the user's Untitled48(1).ipynb notebook.

# Import spaces before torch for ZeroGPU compatibility.
import spaces

import csv
import json
import re
import traceback
from datetime import datetime

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.inspection import permutation_importance


# ------------------------------------------------------------
# QWEN MODEL
# ZeroGPU requires module-level CUDA placement and a decorated
# Gradio event handler for inference.
# ------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)
model = model.to("cuda")
model.eval()
print("Qwen model loaded and prepared for ZeroGPU.")


# ------------------------------------------------------------
# DATASET ANALYSIS TOOLS (from notebook)
# ------------------------------------------------------------
def dataset_overview(df):
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().astype(int).to_dict(),
        "sample": df.head(5).to_dict(orient="records")
    }


def statistical_analysis(df, column):
    if column not in df.columns:
        return f"Column '{column}' does not exist."
    if not pd.api.types.is_numeric_dtype(df[column]):
        return f"Column '{column}' is not numerical."
    return {
        "mean": float(df[column].mean()),
        "median": float(df[column].median()),
        "minimum": float(df[column].min()),
        "maximum": float(df[column].max()),
        "total": float(df[column].sum()),
        "standard_deviation": float(df[column].std())
    }


def group_analysis(df, group_column, value_column):
    if group_column not in df.columns:
        return f"Unknown grouping column: {group_column}"
    if value_column not in df.columns:
        return f"Unknown value column: {value_column}"
    if not pd.api.types.is_numeric_dtype(df[value_column]):
        return f"'{value_column}' must be numerical."
    return df.groupby(group_column)[value_column].agg(
        ["sum", "mean", "count"]
    ).round(2).to_dict(orient="index")


def create_visualization(df, column, chart_type="histogram"):
    if column not in df.columns:
        return f"Unknown column: {column}"
    fig, ax = plt.subplots(figsize=(8, 4))
    if chart_type == "histogram":
        if not pd.api.types.is_numeric_dtype(df[column]):
            plt.close(fig)
            return "Histograms require a numerical column."
        df[column].dropna().plot(kind="hist", bins=20, ax=ax)
    elif chart_type == "bar":
        if df[column].nunique() > 30:
            plt.close(fig)
            return "Too many categories for a bar chart."
        df[column].value_counts().plot(kind="bar", ax=ax)
    elif chart_type == "boxplot":
        if not pd.api.types.is_numeric_dtype(df[column]):
            plt.close(fig)
            return "Boxplots require numerical columns."
        df[column].dropna().plot(kind="box", ax=ax)
    else:
        plt.close(fig)
        return "Unsupported chart type."
    ax.set_title(f"{chart_type.title()} of {column}")
    ax.set_xlabel(column)
    fig.tight_layout()
    plt.close(fig)
    return f"Chart generated for {column} ({chart_type})."


def detect_column_types(data):
    numerical, categorical, datetime_columns, boolean_columns = [], [], [], []
    for column in data.columns:
        series = data[column]
        if pd.api.types.is_bool_dtype(series):
            boolean_columns.append(column)
        elif pd.api.types.is_numeric_dtype(series):
            numerical.append(column)
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_columns.append(column)
        else:
            name = str(column).lower()
            if any(word in name for word in ["date", "time", "timestamp"]):
                parsed = pd.to_datetime(series, errors="coerce")
                if series.notna().any():
                    ratio = parsed.notna().sum() / series.notna().sum()
                    if ratio >= 0.8:
                        datetime_columns.append(column)
                        continue
            categorical.append(column)
    return {
        "numerical": numerical,
        "categorical": categorical,
        "datetime": datetime_columns,
        "boolean": boolean_columns
    }


def analyse_data_quality(data):
    quality_report = {
        "total_rows": int(len(data)),
        "total_columns": int(len(data.columns)),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_values": {},
        "missing_percentage": {},
        "outliers": {}
    }
    for column in data.columns:
        missing = int(data[column].isnull().sum())
        quality_report["missing_values"][column] = missing
        quality_report["missing_percentage"][column] = round(
            missing / len(data) * 100, 2
        ) if len(data) else 0
        if pd.api.types.is_numeric_dtype(data[column]):
            series = data[column].dropna()
            if len(series) > 0:
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                quality_report["outliers"][column] = int(
                    ((series < lower) | (series > upper)).sum()
                )
    return quality_report


def build_dataset_profile(data):
    types = detect_column_types(data)
    quality = analyse_data_quality(data)
    profile = {
        "shape": {"rows": int(len(data)), "columns": int(len(data.columns))},
        "column_types": types,
        "quality": quality,
        "numerical_summary": {},
        "categorical_summary": {},
        "sample_data": data.head(5).to_dict(orient="records")
    }
    for column in types["numerical"]:
        profile["numerical_summary"][column] = data[column].describe().to_dict()
    for column in types["categorical"]:
        profile["categorical_summary"][column] = {
            "unique_values": int(data[column].nunique()),
            "top_values": data[column].value_counts().head(5).to_dict()
        }
    return profile


def column_type_analysis(data):
    return detect_column_types(data)


def data_quality_analysis(data):
    return analyse_data_quality(data)


def complete_dataset_profile(data):
    return build_dataset_profile(data)


# ------------------------------------------------------------
# AUTOML ENGINE (from notebook's final engine)
# ------------------------------------------------------------
automl_models = {}
automl_results_store = {}
automl_explainability_data = {}


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]
    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_features))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def detect_ml_task(data, target_column):
    y = data[target_column]
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    unique_values = y.nunique()
    unique_ratio = unique_values / len(y)
    if unique_values <= 20 and unique_ratio <= 0.2:
        return "classification"
    return "regression"


def run_automl(data, target_column, task="auto", models_store=None, explainability_store=None):
    # Per-browser-session stores are passed by Gradio State.
    models_store = {} if models_store is None else models_store
    explainability_store = {} if explainability_store is None else explainability_store
    if target_column not in data.columns:
        raise ValueError("Target column does not exist.")
    if task not in ["auto", "classification", "regression"]:
        raise ValueError("Task must be auto, classification or regression.")

    clean_data = data.dropna(subset=[target_column]).copy()
    if len(clean_data) < 20:
        raise ValueError("At least 20 labelled rows are required. Preferably use 100+ rows.")

    X = clean_data.drop(columns=[target_column])
    y = clean_data[target_column]

    identifier_pattern = re.compile(
        r"(^id$|_id$|^id_|identifier|username|email)", flags=re.IGNORECASE
    )
    identifier_columns = [
        col for col in X.columns if identifier_pattern.search(str(col))
    ]
    X = X.drop(columns=identifier_columns)

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after identifier removal.")

    empty_columns = X.columns[X.isna().all()].tolist()
    X = X.drop(columns=empty_columns)
    if X.shape[1] == 0:
        raise ValueError("All feature columns are empty.")

    if task == "auto":
        task = detect_ml_task(clean_data, target_column)

    if task == "classification":
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two classes.")
        class_counts = y.value_counts()
        if class_counts.min() < 2:
            raise ValueError("Each class needs at least two observations.")
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42)
        }
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression requires a numeric target column.")
        if y.nunique() < 2:
            raise ValueError("Regression requires at least two distinct target values.")
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Decision Tree": DecisionTreeRegressor(random_state=42)
        }

    test_size, stratify = 0.2, None
    if task == "classification":
        class_counts = y.value_counts()
        test_size = max(test_size, class_counts.size / len(y))
        if class_counts.min() >= 2:
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    explainability_store[target_column] = {
        "X_test": X_test.copy(), "y_test": y_test.copy()
    }

    results, fitted_models = {}, {}
    for name, algorithm in models.items():
        try:
            pipeline = Pipeline([
                ("preprocessing", build_preprocessor(X)),
                ("model", algorithm)
            ])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            if task == "classification":
                metrics = {
                    "accuracy": round(accuracy_score(y_test, predictions), 4),
                    "precision_macro": round(precision_score(
                        y_test, predictions, average="macro", zero_division=0
                    ), 4),
                    "recall_macro": round(recall_score(
                        y_test, predictions, average="macro", zero_division=0
                    ), 4),
                    "f1_macro": round(f1_score(
                        y_test, predictions, average="macro", zero_division=0
                    ), 4)
                }
            else:
                metrics = {
                    "mae": round(mean_absolute_error(y_test, predictions), 4),
                    "rmse": round(np.sqrt(mean_squared_error(y_test, predictions)), 4),
                    "r2": round(r2_score(y_test, predictions), 4)
                }
            results[name] = metrics
            fitted_models[name] = pipeline
        except Exception as error:
            results[name] = {"error": str(error)}

    successful = {name: values for name, values in results.items() if "error" not in values}
    if not successful:
        raise RuntimeError("All candidate models failed. Please check the dataset and target.")

    best_model_name = (
        max(successful, key=lambda name: successful[name]["f1_macro"])
        if task == "classification"
        else min(successful, key=lambda name: successful[name]["rmse"])
    )

    models_store[target_column] = fitted_models
    result_payload = {
        "target": target_column,
        "task": task,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "excluded_identifier_columns": identifier_columns,
        "excluded_empty_columns": empty_columns,
        "model_comparison": results,
        "best_model": best_model_name
    }
    return result_payload, models_store, explainability_store


def explain_model(target_column, model_name, models_store, explainability_store, n_repeats=10):
    if target_column not in models_store:
        raise ValueError(f"No trained models found for target: {target_column}")
    if model_name not in models_store[target_column]:
        raise ValueError(f"Model '{model_name}' not found.")
    if target_column not in explainability_store:
        raise ValueError("Test data unavailable. Please retrain the model using AutoML.")
    model_obj = models_store[target_column][model_name]
    X_test = explainability_store[target_column]["X_test"]
    y_test = explainability_store[target_column]["y_test"]
    importance = permutation_importance(
        model_obj, X_test, y_test, n_repeats=n_repeats,
        random_state=42, n_jobs=-1
    )
    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std
    })
    return importance_df.sort_values(
        by="Importance", ascending=False
    ).reset_index(drop=True)


def automl_analysis(data, target_column, task="auto"):
    result, _, _ = run_automl(data, target_column, task)
    return result


# ------------------------------------------------------------
# AGENT PLANNER + TOOL EXECUTION (from notebook)
# ------------------------------------------------------------
tools = {
    "dataset_overview": dataset_overview,
    "statistical_analysis": statistical_analysis,
    "group_analysis": group_analysis,
    "create_visualization": create_visualization,
    "column_type_analysis": column_type_analysis,
    "data_quality_analysis": data_quality_analysis,
    "complete_dataset_profile": complete_dataset_profile,
    "automl_analysis": automl_analysis
}

PLANNER_INSTRUCTIONS = """
You are an autonomous data analysis planner.

Available tools:
- dataset_overview: {}
- statistical_analysis: {"column": "column_name"}
- group_analysis: {"group_column": "category_column", "value_column": "numeric_column"}
- create_visualization: {"column": "column_name", "chart_type": "histogram|bar|boxplot"}
- column_type_analysis: {}
- data_quality_analysis: {}
- complete_dataset_profile: {}
- automl_analysis: {"target_column": "target_column", "task": "auto|classification|regression"}

Planning rules:
1. Always inspect the dataset first when necessary.
2. Never invent column names.
3. Use statistical_analysis ONLY on numerical columns.
4. Use group_analysis with a categorical grouping column and numerical value column.
5. Never perform numerical analysis on names, usernames or identifiers.
6. Use bar charts for categorical columns.
7. Use histograms and boxplots for numerical columns.
8. Do not generate meaningless analysis.
9. For datasets containing only categorical columns, focus on frequency distributions, uniqueness, missing values and duplicates.
10. Use no more than 5 steps.
11. Avoid repeating tools unnecessarily.
12. If requested analysis is not meaningful for available data, explain why.
13. Use automl_analysis when prediction, model training or machine learning is requested.
14. Select a target column that actually exists.
15. Never use usernames, names or identifiers as prediction targets unless explicitly requested.
16. If the target column is ambiguous, ask the user to specify it rather than guessing.

Return valid JSON only:
{"plan":[{"tool":"complete_dataset_profile","arguments":{}}],"final_goal":"Explain the findings"}
"""


def generate_text(messages, max_new_tokens=400):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(
        output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    ).strip()


def create_agent_plan(question, df):
    return generate_text([
        {"role": "system", "content": PLANNER_INSTRUCTIONS},
        {"role": "user", "content": (
            f"Dataset columns: {list(df.columns)}\n\n"
            f"User request: {question}\n\nCreate an appropriate execution plan. Return valid JSON only."
        )}
    ], max_new_tokens=400)


def execute_agent_plan(question, df):
    raw_plan = create_agent_plan(question, df)
    try:
        start, end = raw_plan.find("{"), raw_plan.rfind("}") + 1
        if start == -1 or end == 0:
            return "Could not generate a valid plan."
        plan_data = json.loads(raw_plan[start:end])
        steps = plan_data.get("plan", [])
        if not isinstance(steps, list) or len(steps) > 5:
            return "Invalid plan: maximum 5 steps."
        results = []
        for step in steps:
            tool_name = step.get("tool")
            arguments = step.get("arguments", {})
            if tool_name not in tools or not isinstance(arguments, dict):
                continue
            try:
                result = tools[tool_name](df, **arguments)
                results.append({
                    "tool": tool_name, "arguments": arguments, "result": result
                })
            except Exception as error:
                results.append({"tool": tool_name, "error": str(error)})
        return results
    except Exception as error:
        return f"Planning error: {error}"


def generate_final_report(question, results):
    context = json.dumps(results, indent=2, default=str)
    return generate_text([
        {"role": "system", "content": (
            "You are a professional data analyst. Explain findings using only "
            "the supplied tool results. Include key findings, important numerical "
            "results, business insights and recommendations. Never invent statistics "
            "or claim something not established by the analysis. If information is "
            "insufficient, say so."
        )},
        {"role": "user", "content": (
            f"Original question: {question}\n\nAnalysis results:\n{context}\n\n"
            "Write a clear analytical report."
        )}
    ], max_new_tokens=400)


# ------------------------------------------------------------
# SESSION MEMORY + SESSION-SCOPED DASHBOARD CALLBACKS
# ------------------------------------------------------------
def save_to_memory(memory, question, results, report=None):
    memory = list(memory or [])
    memory.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "results": results,
        "report": report
    })
    return memory


def clear_memory_state():
    return "Agent memory cleared.", []


def dashboard_upload(file):
    if file is None:
        return "Please upload a CSV or Excel file.", None, None, gr.update(choices=[]), gr.update(choices=[])

    try:
        file_path = file if isinstance(file, str) else file.name
        if file_path.lower().endswith(".csv"):
            with open(file_path, "r", encoding="utf-8-sig", newline="") as handle:
                sample = handle.read(8192)
            try:
                separator = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                separator = ","
            dataframe = pd.read_csv(file_path, sep=separator, encoding="utf-8-sig")
        elif file_path.lower().endswith((".xlsx", ".xls")):
            dataframe = pd.read_excel(file_path)
        else:
            return "Unsupported file format.", None, None, gr.update(choices=[]), gr.update(choices=[])

        dataframe.columns = dataframe.columns.astype(str).str.strip()
        if dataframe.empty:
            return "The uploaded dataset is empty.", None, None, gr.update(choices=[]), gr.update(choices=[])

        columns = dataframe.columns.tolist()
        status = (
            "Dataset uploaded successfully!\n\n"
            f"Rows: {len(dataframe)}\n"
            f"Columns: {len(columns)}\n"
            f"Column names: {', '.join(columns)}"
        )
        return (
            status, dataframe.head(10), dataframe,
            gr.update(choices=columns, value=None),
            gr.update(choices=columns, value=None)
        )
    except Exception as error:
        traceback.print_exc()
        return f"Upload error: {error}", None, None, gr.update(choices=[]), gr.update(choices=[])


@spaces.GPU(duration=60)
def dashboard_analyse(question, dataframe, memory):
    if dataframe is None:
        return "Please upload a dataset first.", memory or []
    if not question or not question.strip():
        return "Please enter a question.", memory or []
    try:
        results = execute_agent_plan(question, dataframe.copy())
        if not isinstance(results, list) or not results:
            return str(results) if results else "No analysis results were generated.", memory or []
        report = generate_final_report(question, results)
        updated_memory = save_to_memory(memory, question, results, report)
        return report, updated_memory
    except Exception as error:
        traceback.print_exc()
        return f"Analysis error: {error}", memory or []


def dashboard_automl_and_update(target_column, task, dataframe, models_store, explainability_store):
    models_store = {} if models_store is None else models_store
    explainability_store = {} if explainability_store is None else explainability_store
    if dataframe is None:
        return (
            "Please upload a dataset first.",
            gr.update(choices=[], value=None), gr.update(choices=[], value=None),
            models_store, explainability_store
        )
    if not target_column:
        return (
            "Please select a target column.",
            gr.update(choices=[], value=None), gr.update(choices=[], value=None),
            models_store, explainability_store
        )
    try:
        result, models_store, explainability_store = run_automl(
            dataframe.copy(), str(target_column), task, models_store, explainability_store
        )
        model_names = list(models_store.get(target_column, {}).keys())
        return (
            json.dumps(result, indent=2, default=str),
            gr.update(choices=dataframe.columns.tolist(), value=target_column),
            gr.update(choices=model_names, value=result["best_model"]),
            models_store, explainability_store
        )
    except Exception as error:
        traceback.print_exc()
        return (
            f"AutoML error: {error}",
            gr.update(choices=[], value=None), gr.update(choices=[], value=None),
            models_store, explainability_store
        )


def get_trained_model_choices(target_column, models_store):
    models_store = models_store or {}
    if not target_column:
        return gr.update(choices=[], value=None)
    available = list(models_store.get(target_column, {}).keys())
    return gr.update(choices=available, value=available[0] if available else None)


def dashboard_explain(target_column, model_name, dataframe, models_store, explainability_store):
    empty = pd.DataFrame(columns=["Feature", "Importance", "Std"])
    if dataframe is None:
        return empty, "Please upload a dataset first."
    if not target_column:
        return empty, "Please select a target column."
    if not model_name:
        return empty, "No trained model available. Train a model using AutoML first."
    try:
        importance_df = explain_model(
            target_column, model_name, models_store or {},
            explainability_store or {}, n_repeats=10
        )
        if importance_df.empty:
            return empty, "No feature importance results were generated."
        return importance_df.head(15), f"Successfully explained {model_name} for target '{target_column}'."
    except Exception as error:
        traceback.print_exc()
        return empty, f"Explainability error: {error}"


# ------------------------------------------------------------
# GRADIO UI (same five tabs as notebook)
# ------------------------------------------------------------
with gr.Blocks(theme=gr.themes.Soft(), title="AI Data Analyst") as demo:
    gr.Markdown(
        "# AI Data Analyst Agent\n"
        "Upload your dataset, ask questions and train machine learning models."
    )

    # Session-scoped data: one user's upload/models/memory are not shared
    # with another browser session.
    dataset_state = gr.State(value=None)
    memory_state = gr.State(value=[])
    models_state = gr.State(value={})
    explainability_state = gr.State(value={})

    with gr.Tab("Dataset"):
        file_input = gr.File(
            label="Upload CSV or Excel",
            file_types=[".csv", ".xlsx", ".xls"],
            type="filepath"
        )
        upload_button = gr.Button("Upload Dataset", variant="primary")
        upload_status = gr.Textbox(label="Upload Status", interactive=False)
        dataset_preview = gr.Dataframe(label="Dataset Preview", interactive=False)

    with gr.Tab("AI Analyst"):
        question_input = gr.Textbox(
            label="Ask your dataset a question",
            placeholder="Analyse the main trends in this dataset.",
            lines=3
        )
        analyse_button = gr.Button("Analyse Dataset", variant="primary")
        analysis_output = gr.Textbox(label="Analysis Report", lines=15, interactive=False)
        analyse_button.click(
            dashboard_analyse,
            inputs=[question_input, dataset_state, memory_state],
            outputs=[analysis_output, memory_state]
        )

    with gr.Tab("AutoML"):
        target_input = gr.Dropdown(choices=[], label="Select Target Column", value=None, interactive=True)
        task_input = gr.Dropdown(
            choices=["auto", "classification", "regression"],
            value="auto", label="ML Task"
        )
        automl_button = gr.Button("Train and Compare Models", variant="primary")
        automl_output = gr.Code(label="Model Comparison Results", language="json")

    with gr.Tab("Explainability"):
        explain_target = gr.Dropdown(choices=[], label="Target Column", interactive=True)
        explain_model_name = gr.Dropdown(choices=[], label="Trained Model", interactive=True)
        explain_button = gr.Button("Explain Model", variant="primary")
        explain_status = gr.Textbox(label="Explainability Status", interactive=False)
        explain_output = gr.Dataframe(label="Feature Importance", interactive=False)

    with gr.Tab("Agent Memory"):
        memory_output = gr.JSON(label="Recent Agent Interactions")
        memory_button = gr.Button("Load Recent Memory")
        memory_button.click(
            lambda memory: (memory or [])[-10:],
            inputs=memory_state, outputs=memory_output
        )
        clear_button = gr.Button("Clear Memory", variant="stop")
        clear_status = gr.Textbox(label="Memory Status")
        clear_button.click(
            clear_memory_state, outputs=[clear_status, memory_state]
        )

    upload_button.click(
        dashboard_upload,
        inputs=file_input,
        outputs=[
            upload_status, dataset_preview, dataset_state,
            target_input, explain_target
        ]
    )
    automl_button.click(
        dashboard_automl_and_update,
        inputs=[
            target_input, task_input, dataset_state,
            models_state, explainability_state
        ],
        outputs=[
            automl_output, explain_target, explain_model_name,
            models_state, explainability_state
        ]
    )
    explain_target.change(
        get_trained_model_choices,
        inputs=[explain_target, models_state],
        outputs=explain_model_name
    )
    explain_button.click(
        dashboard_explain,
        inputs=[
            explain_target, explain_model_name, dataset_state,
            models_state, explainability_state
        ],
        outputs=[explain_output, explain_status]
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
