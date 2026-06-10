import os
import re
import pdfplumber
from sentence_transformers import SentenceTransformer
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
PDF_DIR = os.path.join(os.path.dirname(__file__), "workoutPDF")

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200
BATCH_SIZE = 50

# Photo/image caption lines: credits to YouTube, photographers, etc.
PHOTO_SOURCES = re.compile(
    r'/\s*(YouTube|Instagram|Getty|Pinterest|Flickr|Shutterstock)\b|screen capture',
    re.IGNORECASE,
)
# Whole-line photo credit ending in a proper name, e.g. "... / Kevin Horton"
NAME_CREDIT = re.compile(r'\s/\s[A-Z][a-z]+(\s[A-Z][a-z]+){1,2}\s*$')

WEEKDAYS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}


def is_caption_line(line: str) -> bool:
    if PHOTO_SOURCES.search(line):
        return True
    m = NAME_CREDIT.search(line)
    if m and not any(day in m.group(0) for day in WEEKDAYS):
        return True
    return False


def is_heading(line: str) -> bool:
    """ALL-CAPS section headings like 'DAY 1: SHOULDERS' or 'TRAPEZIUS'."""
    line = line.strip()
    if not (3 <= len(line) <= 70):
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 3:
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= 0.9


def clean_text(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        line = re.sub(r' {2,}', ' ', line).strip()
        if not line:
            lines.append("")
            continue
        if is_caption_line(line):
            continue
        if re.fullmatch(r'\d+', line):  # lone page numbers
            continue
        lines.append(line)
    text = "\n".join(lines)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def extract_text(pdf_path: str) -> str:
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return clean_text("\n\n".join(text_parts))


def split_sections(text: str) -> list[str]:
    """Split on ALL-CAPS headings; prefix sub-sections with their DAY heading."""
    lines = text.split("\n")
    sections = []
    current: list[str] = []
    day_heading = ""

    for line in lines:
        if is_heading(line):
            body = [l for l in current if l.strip()]
            if body and not (len(body) == 1 and is_heading(body[0])):
                sections.append("\n".join(current).strip())
            if re.match(r'^DAY\s*\d', line.strip(), re.IGNORECASE):
                day_heading = line.strip()
                current = [line.strip()]
            else:
                current = [f"{day_heading}\n{line.strip()}" if day_heading else line.strip()]
        else:
            current.append(line)

    if current and any(l.strip() for l in current):
        sections.append("\n".join(current).strip())

    return sections


def chunk_text(text: str) -> list[str]:
    """Merge heading-based sections into chunks, never splitting a section unless oversized."""
    sections = split_sections(text)

    chunks = []
    current = ""

    for section in sections:
        if len(section) > CHUNK_SIZE:
            if current:
                chunks.append(current)
                current = ""
            paragraphs = [p for p in re.split(r'\n\n+', section) if p.strip()]
            piece = ""
            for para in paragraphs:
                if len(piece) + len(para) + 2 <= CHUNK_SIZE:
                    piece += ("\n\n" if piece else "") + para
                else:
                    if piece:
                        chunks.append(piece)
                    while len(para) > CHUNK_SIZE:
                        chunks.append(para[:CHUNK_SIZE].strip())
                        para = para[CHUNK_SIZE - CHUNK_OVERLAP:]
                    piece = para
            if piece:
                chunks.append(piece)
        elif len(current) + len(section) + 2 <= CHUNK_SIZE:
            current += ("\n\n" if current else "") + section
        else:
            chunks.append(current)
            current = section

    if current:
        chunks.append(current)

    return [c.strip() for c in chunks if len(c.strip()) > 80]


def main():
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

    print("Clearing existing data from Supabase...")
    supabase.table("workout_chunks").delete().neq("id", 0).execute()

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDFs\n")

    all_rows = []

    for fname in pdf_files:
        path = os.path.join(PDF_DIR, fname)
        print(f"Parsing: {fname}")
        text = extract_text(path)
        chunks = chunk_text(text)
        print(f"  → {len(chunks)} chunks")

        embeddings = model.encode(chunks, show_progress_bar=False)

        for chunk, embedding in zip(chunks, embeddings):
            all_rows.append({
                "content": chunk,
                "source": fname,
                "embedding": embedding.tolist(),
            })

    print(f"\nUploading {len(all_rows)} chunks to Supabase...")

    for i in range(0, len(all_rows), BATCH_SIZE):
        batch = all_rows[i: i + BATCH_SIZE]
        supabase.table("workout_chunks").insert(batch).execute()
        print(f"  Uploaded {min(i + BATCH_SIZE, len(all_rows))} / {len(all_rows)}")

    print("\nDone! Your workout data is ready in Supabase.")


if __name__ == "__main__":
    main()
