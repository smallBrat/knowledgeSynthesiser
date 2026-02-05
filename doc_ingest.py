"""
Document Ingestion Pipeline

Reads text from PDF, DOCX, and TXT files and saves to summary.txt.
Preserves document structure without summarization or reformatting.
"""

import os
import re
from pathlib import Path
from typing import Optional

try:
    import pdfplumber
except ImportError:                             
    pdfplumber = None

try:
    from docx import Document
except ImportError:
    Document = None


def extract_text_from_pdf(path: str) -> str:
    """
    Extract text from PDF file using pdfplumber.
    
    Args:
        path: Path to PDF file
        
    Returns:
        Extracted text from all pages
        
    Raises:
        ImportError: If pdfplumber is not installed
        Exception: If PDF cannot be read
    """
    if pdfplumber is None:
        raise ImportError(
            "pdfplumber is required for PDF extraction.\n"
            "Install with: pip install pdfplumber"
        )
    
    try:
        text_parts = []
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        
        return "\n\n".join(text_parts)
    
    except Exception as e:
        raise Exception(f"Failed to extract text from PDF: {e}")


def extract_text_from_docx(path: str) -> str:
    """
    Extract text from Word document (.docx) using python-docx.
    
    Args:
        path: Path to DOCX file
        
    Returns:
        Extracted text from all paragraphs
        
    Raises:
        ImportError: If python-docx is not installed
        Exception: If DOCX cannot be read
    """
    if Document is None:
        raise ImportError(
            "python-docx is required for DOCX extraction.\n"
            "Install with: pip install python-docx"
        )
    
    try:
        doc = Document(path)
        paragraphs = []
        
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:  # Skip empty paragraphs
                paragraphs.append(text)
        
        return "\n\n".join(paragraphs)
    
    except Exception as e:
        raise Exception(f"Failed to extract text from DOCX: {e}")


def extract_text_from_txt(path: str) -> str:
    """
    Extract text from plain text file.
    
    Args:
        path: Path to TXT file
        
    Returns:
        File contents as string
        
    Raises:
        Exception: If file cannot be read
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        # Fallback to latin-1 if UTF-8 fails
        try:
            with open(path, "r", encoding="latin-1") as f:
                return f.read()
        except Exception as e:
            raise Exception(f"Failed to read text file: {e}")
    except Exception as e:
        raise Exception(f"Failed to read text file: {e}")


def clean_text(text: str) -> str:
    """
    Apply light normalization to extracted text.
    Preserves structure, removes excessive whitespace.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text with normalized whitespace
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    
    # Remove excessive blank lines (more than 2 consecutive newlines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Normalize spaces (multiple spaces to single space)
    text = re.sub(r"[ \t]+", " ", text)
    
    # Remove leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    
    # Remove leading/trailing blank lines
    text = text.strip()
    
    return text


def extract_document_text(path: str) -> str:
    """
    Extract text from document file, routing to appropriate handler.
    Automatically detects file type based on extension.
    
    Args:
        path: Path to document file
        
    Returns:
        Extracted and cleaned text
        
    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If file type is not supported
        Exception: If extraction fails
    """
    # Validate file exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    # Detect file type
    file_path = Path(path)
    extension = file_path.suffix.lower()
    
    # Route to appropriate extractor
    if extension == ".pdf":
        print(f"Detected file type: PDF")
        raw_text = extract_text_from_pdf(path)
    
    elif extension == ".docx":
        print(f"Detected file type: Word Document (DOCX)")
        raw_text = extract_text_from_docx(path)
    
    elif extension == ".txt":
        print(f"Detected file type: Plain Text")
        raw_text = extract_text_from_txt(path)
    
    else:
        raise ValueError(
            f"Unsupported file type: {extension}\n"
            f"Supported formats: .pdf, .docx, .txt"
        )
    
    # Validate extracted text
    if not raw_text or not raw_text.strip():
        raise Exception("No text could be extracted from the document")
    
    # Clean and return
    return clean_text(raw_text)


def save_to_summary(text: str, output_file: str = "summary.txt") -> None:
    """
    Save extracted text to summary file.
    
    Args:
        text: Text to save
        output_file: Output file path (default: summary.txt)
        
    Raises:
        Exception: If file cannot be written
    """
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:
        raise Exception(f"Failed to write to {output_file}: {e}")


def main():
    """
    Main CLI interface for document ingestion pipeline.
    """
    print("Document Ingestion Pipeline")
    print("=" * 50)
    
    # Prompt for file path
    file_path = input("Enter document file path: ").strip()
    
    if not file_path:
        print("ERROR: No file path provided")
        return
    
    # Remove surrounding quotes if present (common when copy-pasting paths)
    file_path = file_path.strip('"').strip("'")
    
    try:
        # Extract text
        print("\nExtracting text...")
        extracted_text = extract_document_text(file_path)
        
        # Display stats
        char_count = len(extracted_text)
        word_count = len(extracted_text.split())
        line_count = len(extracted_text.split("\n"))
        
        print(f"\nExtraction successful:")
        print(f"  Characters: {char_count:,}")
        print(f"  Words: {word_count:,}")
        print(f"  Lines: {line_count:,}")
        
        # Save to summary.txt
        print("\nSaving to summary.txt...")
        save_to_summary(extracted_text)
        
        print("\nDone! Text saved to summary.txt")
        print("This file can now be used by summarization, flashcard, and RAG pipelines.")
    
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
    
    except ValueError as e:
        print(f"\nERROR: {e}")
    
    except ImportError as e:
        print(f"\nERROR: Missing required library")
        print(f"{e}")
    
    except Exception as e:
        print(f"\nERROR: {e}")


if __name__ == "__main__":
    main()
