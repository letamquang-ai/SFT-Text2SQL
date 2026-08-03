import re

def get_filtered_sql_statements(database_schema: str, tables: list) -> str:
    # Parse out all table statements from the schema first
    pattern = re.compile(
        r'(CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([^\s(]+).*?\);)', 
        re.DOTALL | re.IGNORECASE
    )
    
    parsed_tables = []
    
    # Pass 1: Catalog every table in the schema
    for statement, raw_table_name in pattern.findall(database_schema):
        clean_name = re.sub(r'[`"\[\]]', '', raw_table_name)
        if '.' in clean_name:
            clean_name = clean_name.split('.')[-1]
            
        parsed_tables.append({
            'statement': statement.strip(),
            'original_name': clean_name,       # e.g., 'Manufacturers' or 'manufacturers'
            'lower_name': clean_name.lower()   # Always 'manufacturers' for matching
        })
        
    indices_to_keep = set()
    
    # Pass 2: Evaluate our targets against the cataloged tables
    for target in tables:
        target_lower = target.strip().lower()
        
        # Find all potential matches in the schema for this specific target
        matches = []
        for i, pt in enumerate(parsed_tables):
            pt_lower = pt['lower_name']
            
            # Check exact match or plural/singular
            if pt_lower == target_lower or pt_lower == target_lower + 's' or pt_lower + 's' == target_lower:
                matches.append((i, pt))
                
        if matches:
            # Filter matches to see if any contain uppercase letters 
            # (.islower() is False if the name is 'Manufacturers', 'MANUFACTURERS', etc.)
            upper_matches = [(i, pt) for i, pt in matches if not pt['original_name'].islower()]
            
            if upper_matches:
                # Priority 1: An uppercase version exists, keep its index
                indices_to_keep.add(upper_matches[0][0])
            else:
                # Priority 2: Only lowercase exists, keep its index
                indices_to_keep.add(matches[0][0])

    # Reconstruct the output string maintaining the exact order they appeared in the original schema
    filtered_statements = []
    for i, pt in enumerate(parsed_tables):
        if i in indices_to_keep:
            filtered_statements.append(pt['statement'])
            
    return "\n\n".join(filtered_statements) + ("\n\n" if filtered_statements else "")
