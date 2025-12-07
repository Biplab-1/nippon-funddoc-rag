import os
import urllib.request

# Create folder for PDFs
os.makedirs("scheme_docs", exist_ok=True)

print("📥 Downloading Mutual Fund PDFs (demo)...")

pdf_urls = [
    # You can replace with real Nippon/Groww links later
    "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=50000",  # dummy
]

for i, url in enumerate(pdf_urls):
    filename = f"scheme_docs/nippon_scheme_{i+1}.pdf"
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"✅ Downloaded: {filename}")
    except Exception as e:
        # Fallback: create simple dummy text file (NO rupee symbol)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(
                f"Sample scheme document {i+1}. NAV: 45.23, AUM: 12450 Cr, Expense Ratio: 0.78 percent."
            )
        print(f"⚠️ Download failed, created dummy file: {filename}")

print("🎉 scheme_docs folder ready!")
