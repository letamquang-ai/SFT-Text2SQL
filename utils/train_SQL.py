import copy
import json
import pandas as pd
import tqdm
import re
from filter_selected_tables import get_filtered_sql_statements

df = pd.read_csv("../dataset/pre_train.csv",encoding="utf-8")
results = []

pre_list = df['predicted_tables'].tolist()
print(pre_list)

df = pd.read_csv("../dataset/train_dataset_cropped.csv",encoding="utf-8")
results = []

Database_table_dict = {}
max_length = 0
messages = []
database_schema = ""
if "database_schema" not in df.columns:
    df2 = pd.read_csv("../dataset/table_schema_reference_cropped.csv", encoding="utf-8")
    for i in range(len(df2['Reference_group'])):
        database_schema += df2['Reference_group'][i]
        database_schema += "\n"

    df2 = pd.read_csv("../dataset/table_schema_no_reference_cropped.csv",encoding="utf-8")
    for i in range(len(df2['noReference_group'])):
        database_schema += df2['noReference_group'][i]
        database_schema += "\n"

print(database_schema)

list_check = []
new_df = []
for i in range(len(df['db_id'])):
    question = df['question'][i]
    query = df['query'][i]
    db_id = df['db_id'][i].replace(" ", "")
    correct_tables = df['correct_tables'][i].split(', ')
    if str(pre_list[i]) == "nan":
        predicted_tables = set()
    else:
        predicted_tables = set(pre_list[i].split(', '))
    train_tables = list(set(correct_tables) | predicted_tables)
    filtered_sql_statements = get_filtered_sql_statements(database_schema, train_tables)
    new_df.append([db_id,query,question,filtered_sql_statements])
    if len(filtered_sql_statements) == 0:
        list_check.append(i)

print()
print(list_check)

new_df = pd.DataFrame(new_df, columns = ['db_id','query','question','database_schema'])
new_df.to_csv('../dataset/train_dataset.csv',index=False,encoding='utf-8')
