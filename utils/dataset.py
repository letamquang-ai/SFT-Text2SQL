import json
import re
import pandas as pd

with open("../data/tables.json") as f:
    tables_data = json.load(f)

TYPE_MAP = {
    "text": "VARCHAR(255)",
    "number": "INTEGER",
    "time": "DATETIME",
    "boolean": "BOOLEAN",
    "others": "VARCHAR(255)",
}

def col_type_to_sql(t):
    return TYPE_MAP.get(t, "VARCHAR(255)")

def build_create_statements(db):
    table_names = db["table_names_original"]
    column_names = db["column_names_original"]
    column_types = db["column_types"]
    foreign_keys = db.get("foreign_keys", [])

    cols_by_table = {i: [] for i in range(len(table_names))}
    for (tbl_idx, col_name), col_type in zip(column_names, column_types):
        if tbl_idx == -1:
            continue
        sql_type = col_type_to_sql(col_type)
        cols_by_table[tbl_idx].append([col_name, sql_type])

    fk_suffix = {}
    for col_idx, ref_col_idx in foreign_keys:
        ref_tbl_idx, ref_col_name = column_names[ref_col_idx]
        ref_tbl_name = table_names[ref_tbl_idx]
        fk_suffix[col_idx] = f"REFERENCES {ref_tbl_name}({ref_col_name})"

    statements = []
    for tbl_idx, tbl_name in enumerate(table_names):
        cols = cols_by_table.get(tbl_idx, [])
        if not cols:
            continue
        col_strs = []
        col_idx_iter = [i for i, (t, _) in enumerate(column_names) if t == tbl_idx]
        for col_idx, (col_name, sql_type) in zip(col_idx_iter, cols):
            piece = f"{col_name} {sql_type}"
            if col_idx in fk_suffix:
                piece += f" {fk_suffix[col_idx]}"
            col_strs.append(piece)
        cols_str = ", ".join(col_strs)
        create_sql = f"CREATE TABLE `{tbl_name}` ( {cols_str} );"
        statements.append((tbl_name, create_sql))
    return statements

rows = []
seen_lower = set()
for db in tables_data:
    db_id = db["db_id"]
    statements = build_create_statements(db)
    if not statements:
        continue

    for tbl_name, create_sql in statements:
        key = tbl_name.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        rows.append({"db_id": db_id, "table": create_sql})

df = pd.DataFrame(rows, columns=["db_id", "table"])
print(f"Total tables: {df.shape[0]}")

df_samples = df.sample(frac=0.6, random_state=32).sort_values("db_id").copy()
print(f"Sampled tables: {df_samples.shape[0]}")

def referenced_tables(s):
    return set(t.lower() for t in re.findall(r"REFERENCES\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", s))

def own_table_name(s):
    m = re.match(r"CREATE TABLE `([^`]+)`", s)
    return m.group(1).lower() if m else None

db_tables = df.groupby("db_id")["table"].apply(lambda col: set(col.apply(own_table_name)))

def is_broken(row):
    refs = referenced_tables(row["table"])
    valid = db_tables.get(row["db_id"], set())
    return any(r not in valid for r in refs)

df_samples["broken"] = df_samples.apply(is_broken, axis=1)
broken_dbs = df_samples[df_samples["broken"]]["db_id"].unique()

df_samples = df_samples[~df_samples["db_id"].isin(broken_dbs)].drop(columns="broken").copy()

def has_fk(s):
    body = s.split("`", 2)[-1] if s.count("`") >= 2 else s
    return "REFERENCES" in body.upper()

df_samples["has_fk"] = df_samples["table"].apply(has_fk)
db_has_fk = df_samples.groupby("db_id")["has_fk"].any()
df_samples["db_has_fk"] = df_samples["db_id"].map(db_has_fk)

# 0 = no REFERENCES, 1 = contains REFERENCES
df_samples['_has_references'] = (
    df_samples['table']
    .str.contains(r'\bREFERENCES\b', case=False, na=False)
    .astype(int)
)

df_samples = (
    df_samples
    .sort_values(['db_id', '_has_references'], kind='stable')
    .drop(columns='_has_references')
)

print(f"Processed sampled tables: {df_samples.shape[0]}")

# Export schema files
df_reference = df_samples[df_samples["db_has_fk"]][["table"]].rename(columns={"table": "Reference_group"})
df_no_reference = df_samples[~df_samples["db_has_fk"]][["table"]].rename(columns={"table": "noReference_group"})

df_reference.to_csv("../dataset/table_schema_reference_cropped.csv", index=False)
df_no_reference.to_csv("../dataset/table_schema_no_reference_cropped.csv", index=False)

print(f"Table schema reference: {df_reference.shape[0]}")
print(f"Table schema no reference: {df_no_reference.shape[0]}")

# --- 1. PROCESS THE QUERIES FIRST ---
with open("../data/train_spider.json") as f:
    train_data = json.load(f)
with open("../data/train_others.json") as f:
    train_others = json.load(f)
with open("../data/dev.json") as f:
    dev = json.load(f)

train_data.extend(train_others)
train_data.extend(dev)

def extract_table_name(create_sql):
    m = re.match(r"CREATE TABLE `?([^`\s(]+)`?", create_sql)
    return m.group(1) if m else None

def get_tables_from_query(query):
    tables = set()
    for m in re.finditer(r"(?:FROM|JOIN)\s+([`\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", query, re.IGNORECASE):
        tables.add(m.group(2))
    return tables

df_samples["table_name"] = df_samples["table"].apply(extract_table_name)

allowed_tables = (
    df_samples.groupby("db_id")["table_name"]
    .apply(lambda s: set(t.lower() for t in s if t is not None))
    .to_dict()
)

query_rows = []
for ex in train_data:
    db_id = ex["db_id"]
    if db_id not in allowed_tables:
        continue

    ref_tables = get_tables_from_query(ex["query"])
    if not ref_tables:
        continue

    ref_tables_lower = set(t.lower() for t in ref_tables)
    allowed_lower = allowed_tables[db_id]

    if not ref_tables_lower.issubset(allowed_lower):
        continue

    query_rows.append({
        "db_id": db_id,
        "question": ex["question"],
        "query": ex["query"],
        "correct_tables": ', '.join(ref_tables_lower),
    })

query_data = pd.DataFrame(query_rows, columns=["db_id", "question", "query", "correct_tables"])
print(f"Total queries: {query_data.shape[0]}")


# --- 2. NOW GENERATE THE DB_TABLE MAPPING ---
db_table = dict()
for index, row in query_data.iterrows():
    correct_tables = row['correct_tables'].split(', ')
    db_id = row['db_id']
    for table in correct_tables:
        if db_table.get(table) is not None and db_table.get(table) != db_id:
            print(f"Conflict detected for table '{table}' between {db_table[table]} and {db_id}!")
        db_table[table] = db_id

with open('../dataset/db_table.json', 'w') as file:
    json.dump(db_table, file)


# --- 3. TRAIN/TEST SPLIT AND SAVE ---
train_parts = []
test_parts = []

for db_id, group in query_data.groupby("db_id"):
    group = group.sample(frac=1, random_state=32)
    if len(group) < 16:
        train_parts.append(group)
        continue
    split_idx = int(len(group) * 0.9)
    train_parts.append(group.iloc[:split_idx])
    test_parts.append(group.iloc[split_idx:])

df_train = pd.concat(train_parts).reset_index(drop=True)
df_test = pd.concat(test_parts).reset_index(drop=True)

df_train.to_csv("../dataset/train_dataset_cropped.csv", index=False)
df_test.to_csv("../dataset/test_dataset_cropped.csv", index=False)

print(f"Train queries: {df_train.shape[0]}")
print(f"Test queries: {df_test.shape[0]}")