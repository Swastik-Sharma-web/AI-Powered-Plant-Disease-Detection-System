"""
Fix duplicate empty header rows in Tables 8 and 9 of IP_FINAL_2_v3.docx
"""
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc_path = r"c:\Users\sswas\Desktop\Hackathon\IP_FINAL_2_v3.docx"
doc = Document(doc_path)

def remove_empty_rows(table):
    """Remove rows where all cells are empty."""
    rows_to_remove = []
    for i, row in enumerate(table.rows):
        if all(c.text.strip() == '' for c in row.cells):
            rows_to_remove.append(row._tr)
    for tr in rows_to_remove:
        tr.getparent().remove(tr)
    print(f"  Removed {len(rows_to_remove)} empty rows")

# Fix table 8 (metrics) and table 9 (comparison)
for idx in [7, 8]:  # 0-indexed = tables 8 and 9
    tbl = doc.tables[idx]
    print(f"Fixing Table {idx+1}:")
    remove_empty_rows(tbl)

doc.save(doc_path)
print("Saved!")

# Verify
doc2 = Document(doc_path)
for idx in [7, 8]:
    tbl = doc2.tables[idx]
    print(f"\nTable {idx+1} after fix:")
    for row in tbl.rows:
        print("  | " + " | ".join(c.text for c in row.cells) + " |")
