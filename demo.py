import os
import re
import copy
import json
import sqlite3
import torch
import pandas as pd
import gradio as gr
# MINIMAL CHANGE: Imported AutoModelForCausalLM and PeftModel instead of AutoPeftModelForCausalLM
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- 1. Configuration & Paths ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_MODEL_PATH = 'models/Qwen2.5-7B-Instruct'
TABLE_LORA_PATH = 'models/sft_table/checkpoint-4365'
SQL_LORA_PATH   = 'models/sft_SQL/checkpoint-896'

print(f"Loading models on {DEVICE}...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)

# MINIMAL CHANGE: Load the base model ONCE to save VRAM
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH, trust_remote_code=True, device_map='auto'
)

# MINIMAL CHANGE: Load the Table LoRA as the first adapter, then load the SQL LoRA as a second adapter
model = PeftModel.from_pretrained(base_model, TABLE_LORA_PATH, adapter_name="table")
model.load_adapter(SQL_LORA_PATH, adapter_name="sql")

with open('dataset/db_table.json', 'r') as file:
    db_table = json.load(file)

print("Models loaded successfully!")

# --- 2. Load and Chunk Schemas ---
max_token = 1100
accept_token = max_token - 170
tab_str = ""
schema_slicing = []
SCHEMA_DB = {} 

create_table_pattern = re.compile(r'(CREATE TABLE `([^`]+)` \([^;]+\);)')

def replace_cur_year(query):
    return re.sub(
        "YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", query, flags=re.IGNORECASE
    )

def postprocess(query):
    query = query.replace('> =', '>=').replace('< =', '<=').replace('! =', '!=')
    return query

def extract_tables(query):
    pattern = r'\b(?:FROM|JOIN|INTO|UPDATE)\s+([a-zA-Z_][a-zA-Z0-9_]*)'
    return re.findall(pattern, query, re.IGNORECASE)

def process_schema_csv(filepath, col_name):
    global tab_str
    try:
        df = pd.read_csv(filepath, encoding="utf-8")
        for index, row in df.iterrows():
            table_group = row[col_name]
            
            matches = create_table_pattern.findall(table_group)
            for match in matches:
                full_stmt, table_name = match
                SCHEMA_DB[table_name.lower()] = full_stmt

            tab_str_elder = copy.deepcopy(tab_str)
            tab_str += table_group + "\n"
            check_token = tokenizer(f"{tab_str}", add_special_tokens=False)
            if len(check_token["input_ids"]) > accept_token:
                schema_slicing.append(tab_str_elder)
                tab_str = table_group + "\n"
    except Exception as e:
        print(f"Warning: Could not load {filepath} - {e}")

process_schema_csv("dataset/table_schema_reference_cropped.csv", "Reference_group")
process_schema_csv("dataset/table_schema_no_reference_cropped.csv", "noReference_group")
if len(tab_str) > 0:
    schema_slicing.append(tab_str)

# --- 3. Inference & DB Helpers ---
def predict(messages, current_model, max_new_tokens=512):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(DEVICE)

    generated_ids = current_model.generate(
        model_inputs.input_ids,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id 
    )
    
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

def execute_sql(db_id, query):
    """Connects to the Spider SQLite database and executes the predicted query."""
    if not db_id:
        return pd.DataFrame({"Error": ["Please provide a Database ID."]})
        
    db_path = f"data/database/{db_id.strip()}/{db_id.strip()}.sqlite"
    
    if not os.path.exists(db_path):
        return pd.DataFrame({"Error": [f"Database file not found at: {db_path}"]})
        
    try:
        conn = sqlite3.connect(db_path)
        # Read the query results directly into a pandas dataframe for Gradio
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return pd.DataFrame({"Result": ["Query executed successfully, but returned 0 rows."]})
        return df
        
    except Exception as e:
        return pd.DataFrame({"Execution Error": [str(e)]})

# --- 4. The Single Input Workflow ---
def process_query(question):
    # Step 1: Predict Tables
    selected_table_set = set()
    table_pattern = re.compile(r'-- Tables: ([\w, ]+);')
    
    # MINIMAL CHANGE: Activate the table extraction adapter
    model.set_adapter("table")
    
    for schema in schema_slicing:
        selected_table_str = ', '.join(list(selected_table_set)) if selected_table_set else "None"
        
        table_instruction = f" I want you to act as a relation extraction robot for a sample SQL table. You only need to return the tables related to the user's input question. Below are instructions describing the relationship between tables. Please write a response that appropriately completes the request. \n##instruction:{schema}"
        table_input = f"{question}######selected_table: {selected_table_str}."
        
        messages = [
            {"role": "system", "content": table_instruction},
            {"role": "user", "content": table_input}
        ]
        
        # MINIMAL CHANGE: Pass the unified model
        response = predict(messages, model)
        
        if "#None#" not in response:
            match = re.search(table_pattern, response)
            if match:
                tables = match.group(1).split(', ')
                for t in tables:
                    selected_table_set.add(t.strip())

    predicted_tables_str = ", ".join(list(selected_table_set)) if selected_table_set else "None"

    # Step 2: Fetch CREATE TABLE statements
    extracted_schemas = []
    for t in selected_table_set:
        clean_name = t.lower().strip()
        if clean_name in SCHEMA_DB:
            extracted_schemas.append(SCHEMA_DB[clean_name])
    
    schema_block = "\n".join(extracted_schemas)

    # Step 3: Generate Final SQL
    sql_instruction = f"I want you to act as a SQL terminal in front of an example database, you need only to return the sql command to me.Below is an instruction that describes a task, Write a response that appropriately completes the request. \n##instruction:\n{schema_block}"
    
    sql_messages = [
        {"role": "system", "content": sql_instruction},
        {"role": "user", "content": question}
    ]
    
    # MINIMAL CHANGE: Switch to the SQL generation adapter
    model.set_adapter("sql")
    
    # MINIMAL CHANGE: Pass the unified model
    sql_response = predict(sql_messages, model)
    sql_match = re.search(r"-- SQL: (.*?);", sql_response, re.DOTALL)
    final_sql = sql_match.group(1).strip() if sql_match else sql_response
    final_sql = replace_cur_year(postprocess(final_sql))

    if final_sql[:6] != "SELECT":
        final_sql = "SELECT * FROM organization WHERE continent > 2000"
    
    # Step 4: Execute against SQLite
    first_table = extract_tables(final_sql)[0] if extract_tables(final_sql) else ""
    db_id = db_table.get(first_table.lower(), "")
    results_df = execute_sql(db_id, final_sql)
    
    return predicted_tables_str, final_sql, results_df

# --- 5. Gradio Interface ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Text2SQL with Live Execution")
    gr.Markdown("Pipeline: **Schema Retrieval** ➔ **SQL Generation** ➔ **SQL Execution**")
    
    with gr.Row():
        with gr.Column(scale=1):
            user_query = gr.Textbox(
                label="Natural Language Question", 
                placeholder="e.g., What is the id of the shortest trip?",
                lines=2
            )
            submit_btn = gr.Button("Generate & Run SQL", variant="primary")
            
        with gr.Column(scale=2):
            out_tables = gr.Textbox(label="1. Retrieved Tables", interactive=False)
            out_sql = gr.Code(label="2. Generated SQL Query", language="sql")
            
    # New row for the execution results at the bottom
    with gr.Row():
        out_results = gr.Dataframe(label="3. Execution Results", interactive=False)
            
    submit_btn.click(
        fn=process_query,
        inputs=[user_query],
        outputs=[out_tables, out_sql, out_results]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)
