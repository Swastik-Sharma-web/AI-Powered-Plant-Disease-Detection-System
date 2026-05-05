import docx

doc_path = r"c:\Users\sswas\Desktop\Hackathon\IP_FINAL_2_v3.docx"
doc = docx.Document(doc_path)

print(f"Total paragraphs: {len(doc.paragraphs)}")
print(f"Total tables: {len(doc.tables)}")
print(f"Total inline images (approximate): {doc.inline_shapes.count}")
print()
print("=== KEY SECTIONS ===")
for i, para in enumerate(doc.paragraphs):
    t = para.text.strip()
    if t and (t.startswith(('1.','2.','3.','4.','5.','6.','7.','8.','9.','Result','References','Experimental','Fig','Figure','Table')) or 'Accuracy' in t or 'F1' in t):
        print(f"[{i}] {t[:120]}")

print()
print("=== TABLES ===")
for i, tbl in enumerate(doc.tables):
    print(f"\nTable {i+1}:")
    for row in tbl.rows:
        print("  | " + " | ".join(c.text for c in row.cells) + " |")
