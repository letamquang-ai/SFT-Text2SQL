import copy
import json
import pandas as pd
import tqdm
import re
import math
import numpy as np
from filter_selected_tables import get_filtered_sql_statements

df = pd.read_csv("../dataset/pre_test.csv",encoding="utf-8")
results = []

pre_list = df['predicted_tables'].tolist()
print(pre_list)

for item in pre_list:
    item = str(item)
    if item == "nan":
        print(f"Found nan: {item}")

df = pd.read_csv("../dataset/table_schema_reference_cropped.csv",encoding="utf-8")
database_schema = ""
for i in range(len(df['Reference_group'])):
    database_schema += df['Reference_group'][i]
    database_schema += "\n"

df = pd.read_csv("../dataset/table_schema_no_reference_cropped.csv",encoding="utf-8")
for i in range(len(df['noReference_group'])):
    database_schema += df['noReference_group'][i]
    database_schema += "\n"

print(database_schema)

df = pd.read_csv("../dataset/test_dataset_cropped.csv",encoding="utf-8")
Database_table_dict = {}
max_length = 0
messages = []

list_check = []
list_check_table = []
new_df = []
for i in range(len(df['db_id'])):
    question = df['question'][i]
    query = df['query'][i]
    correct_tables = df['correct_tables'][i]
    db_id = df['db_id'][i].replace(" ", "")
    
    if str(pre_list[i]) == "nan":
        predicted_tables = ["organization"]
    else:
        predicted_tables = pre_list[i].split(', ')
    if "none" in str(pre_list[i]).lower():
        print("++++++++++++++++++++++++++")
        predicted_tables = ["organization"]
    filtered_sql_statements = get_filtered_sql_statements(database_schema, predicted_tables)
    new_df.append([db_id,query,question,filtered_sql_statements])

    if len(filtered_sql_statements) == 0:
        list_check.append(i)
        list_check_table.append(predicted_tables)

print()
print(list_check)
print(list_check_table)

new_df = pd.DataFrame(new_df, columns = ['db_id','query','question','database_schema'])
new_df.to_csv('../dataset/test_dataset.csv',index=False,encoding='utf-8')
