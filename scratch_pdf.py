# Scratch PDF Processing
import pymupdf4llm

# Load the PDF file
pdf_path = "data/raw_pdfs/2024_Apple.pdf"

# Create to markdown
markdown = pymupdf4llm.to_markdown(pdf_path, pages= list(range(13,23)))  # Convert the first 10 pages to markdown
# Print the markdown output
print(markdown[0:2000])  # Print the first 2000 characters of the markdown output
