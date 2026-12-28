"""
Downloads the official public AICTE Model Curriculum PDF for B.Tech in
Computer Science & Engineering (Artificial Intelligence and Data Science).
Verifies the document has >= 40 pages as required.
"""
import os
import sys
import urllib.request
from pypdf import PdfReader

PDF_URL = "https://www.aicte.gov.in/sites/default/files/CS%20(AIDS).pdf"
OUT_PATH = os.path.join("data", "AICTE_BTech_AIDS_Model_Curriculum.pdf")


def main():
    os.makedirs("data", exist_ok=True)
    if os.path.exists(OUT_PATH):
        print(f"[OK] Document already exists at {OUT_PATH}")
    else:
        print("[INFO] Downloading AICTE Model Curriculum (B.Tech AI & DS)...")
        req = urllib.request.Request(
            PDF_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp, open(OUT_PATH, "wb") as f:
                f.write(resp.read())
            print(f"[OK] Saved to {OUT_PATH}")
        except Exception as exc:
            print(f"[ERROR] Auto-download failed: {exc}")
            print("Please download manually from:")
            print(f"  {PDF_URL}")
            print("and place it at:")
            print(f"  {OUT_PATH}")
            sys.exit(1)

    reader = PdfReader(OUT_PATH)
    num_pages = len(reader.pages)
    print(f"[OK] Verified PDF page count: {num_pages} pages.")
    if num_pages < 40:
        print("[WARN] Document has fewer than 40 pages. Please provide a 40+ page public PDF.")
        sys.exit(1)


if __name__ == "__main__":
    main()
