#!/usr/bin/env python3
"""
Script to analyze token distribution in response.txt files.

Usage:
    python tmp.py <directory_path> [--encoding <encoding>] [--output <output_file>]

Example:
    python tmp.py runs/evolrule_parallel_8_batch_level1
    python tmp.py runs/evolrule_parallel_8_batch_level1 --encoding cl100k_base --output token_distribution.png
"""

import os
import argparse
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False
    print("Warning: tiktoken not installed. Using word count as approximation.")
    print("Install with: pip install tiktoken")


def count_tokens_tiktoken(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens using tiktoken."""
    if not HAS_TIKTOKEN:
        raise ImportError("tiktoken is required for token counting")
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def count_tokens_approx(text: str) -> int:
    """Approximate token count using word count (rough estimate: 1 token ≈ 0.75 words)."""
    word_count = len(text.split())
    return int(word_count / 0.75)


def find_response_files(directory: str) -> list:
    """Find all files ending in 'response.txt' in the given directory (recursively)."""
    directory = Path(directory)
    if not directory.exists():
        raise ValueError(f"Directory does not exist: {directory}")
    
    pattern = str(directory / "**" / "*response.txt")
    files = glob.glob(pattern, recursive=True)
    return sorted(files)


def count_tokens_in_file(file_path: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens in a single file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        if HAS_TIKTOKEN:
            return count_tokens_tiktoken(text, encoding_name)
        else:
            return count_tokens_approx(text)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return 0


def plot_distribution(token_counts: list, output_file: str = None):
    """Create a distribution plot of token counts."""
    if not token_counts:
        print("No token counts to plot!")
        return
    
    token_counts = np.array(token_counts)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Set max x-axis value and create bins relative to it
    max_x = 17000
    num_bins = 50
    bins = np.linspace(0, max_x, num_bins + 1)
    
    # Histogram
    ax.hist(token_counts, bins=bins, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Number of Tokens', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Token Count Distribution', fontsize=14, fontweight='bold')
    ax.set_xlim(0, max_x)
    ax.grid(True, alpha=0.3)
    
    # Add statistics
    mean_tokens = np.mean(token_counts)
    median_tokens = np.median(token_counts)
    std_tokens = np.std(token_counts)
    min_tokens = np.min(token_counts)
    max_tokens = np.max(token_counts)
    
    stats_text = f'Mean: {mean_tokens:.1f}\nMedian: {median_tokens:.1f}\nStd: {std_tokens:.1f}\nMin: {min_tokens}\nMax: {max_tokens}\nN: {len(token_counts)}'
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                 fontsize=10, family='monospace')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {output_file}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Analyze token distribution in response.txt files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('directory', type=str, help='Directory to search for response.txt files')
    parser.add_argument('--encoding', type=str, default='cl100k_base',
                        help='Tiktoken encoding name (default: cl100k_base). Common options: cl100k_base, p50k_base, r50k_base')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path for the plot (default: show interactively)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print progress information')
    
    args = parser.parse_args()
    
    # Find all response.txt files
    if args.verbose:
        print(f"Searching for *response.txt files in: {args.directory}")
    
    response_files = find_response_files(args.directory)
    
    if not response_files:
        print(f"No files ending in 'response.txt' found in {args.directory}")
        return
    
    print(f"Found {len(response_files)} response.txt files")
    
    # Count tokens in each file
    token_counts = []
    for i, file_path in enumerate(response_files, 1):
        if args.verbose and i % 100 == 0:
            print(f"Processing file {i}/{len(response_files)}...")
        
        token_count = count_tokens_in_file(file_path, args.encoding)
        token_counts.append(token_count)
    
    # Print summary statistics
    token_counts_array = np.array(token_counts)
    print("\n" + "="*50)
    print("Token Count Statistics")
    print("="*50)
    print(f"Total files: {len(token_counts)}")
    print(f"Mean tokens: {np.mean(token_counts_array):.2f}")
    print(f"Median tokens: {np.median(token_counts_array):.2f}")
    print(f"Std deviation: {np.std(token_counts_array):.2f}")
    print(f"Min tokens: {np.min(token_counts_array)}")
    print(f"Max tokens: {np.max(token_counts_array)}")
    print(f"Total tokens: {np.sum(token_counts_array):,}")
    print("="*50 + "\n")
    
    # Create distribution plot
    plot_distribution(token_counts, args.output)


if __name__ == "__main__":
    main()

