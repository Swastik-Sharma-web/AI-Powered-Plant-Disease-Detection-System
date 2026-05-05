import docx

doc_path = r"c:\Users\sswas\Desktop\Hackathon\IP_FINAL_2_v2.docx"
doc = docx.Document(doc_path)

print("=== FIRST 90 PARAGRAPHS ===")
for i, para in enumerate(doc.paragraphs[:91]):
    style = para.style.name
    text = para.text.strip()
    if text:
        print(f"[{i}] [{style}] {repr(text[:300])}")
