from docx import Document
import sys

def read_docx(path, max_chars=20000):
    doc = Document(path)
    lines = []
    for p in doc.paragraphs:
        if p.text.strip():
            lines.append(p.text)
    text = '\n'.join(lines)
    print(text[:max_chars])
    if len(text) > max_chars:
        print(f"\n... TRUNCATED at {max_chars} chars (total: {len(text)} chars)")
    return text

if __name__ == "__main__":
    path = sys.argv[1]
    max_chars = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    full_text = read_docx(path, max_chars)
    # Also save full text to a file
    out_path = path.rsplit('.', 1)[0] + '_extracted.txt'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(full_text)
    print(f"\nFull text saved to: {out_path}")
