#!/usr/bin/env python3
"""
Basic Analysis Example
======================

This script demonstrates how to use the Fantastic Bugs toolkit to detect
invalid questions in AI benchmarks. It works entirely on CPU.

Usage:
    python examples/basic_analysis.py

Requirements:
    pip install -e .  # Core dependencies only
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from huggingface_hub import snapshot_download

from src.analyze import analyze
from src.config import GD2FILENAME, METRICS, VOTES


def main():
    print("=" * 60)
    print("Fantastic Bugs - Basic Analysis Example")
    print("=" * 60)

    # =========================================================================
    # Step 1: Download the dataset from HuggingFace
    # =========================================================================
    print("\n📥 Step 1: Downloading dataset from HuggingFace...")
    
    data_folder = snapshot_download(
        repo_id="stair-lab/fantastic-bugs",
        repo_type="dataset",
    )
    print(f"   Dataset downloaded to: {data_folder}")

    # =========================================================================
    # Step 2: Load a response matrix (GSM8K example)
    # =========================================================================
    print("\n📊 Step 2: Loading GSM8K response matrix...")
    
    # The response matrix has models as rows and questions as columns
    # Each cell is 1 (correct) or 0 (incorrect)
    dataset_name = "gsm"
    filename = GD2FILENAME[dataset_name]
    filepath = Path(data_folder) / "raw" / filename
    
    df = pd.read_pickle(filepath)
    print(f"   Shape: {df.shape[0]} models × {df.shape[1]} questions")
    print(f"   Models: {list(df.index[:5])}... (showing first 5)")

    # =========================================================================
    # Step 3: Run the analysis
    # =========================================================================
    print("\n🔍 Step 3: Running statistical analysis...")
    print("   Computing:")
    print("   - Tetrachoric correlation (item-item correlations)")
    print("   - Scalability coefficients (Mokken scaling)")
    print("   - Item-total correlation")
    
    results = analyze(df)
    print(f"   ✅ Analysis complete! {len(results)} questions analyzed.")

    # =========================================================================
    # Step 4: Examine the results
    # =========================================================================
    print("\n📈 Step 4: Examining results...")
    
    # Show the columns we computed
    print(f"\n   Available metrics: {METRICS}")
    print(f"   Voting schemes: {VOTES}")
    
    # Show summary statistics
    print("\n   📊 Metric Summary Statistics:")
    for metric in METRICS:
        values = results[metric]
        print(f"   {metric:25s}: min={values.min():.3f}, max={values.max():.3f}, mean={values.mean():.3f}")

    # =========================================================================
    # Step 5: Find the most suspicious questions
    # =========================================================================
    print("\n🚨 Step 5: Finding most suspicious questions...")
    
    # Sort by tetrachoric correlation (lowest = most suspicious)
    suspicious = results.nsmallest(10, "tetrachoric")
    
    print("\n   Top 10 Most Suspicious Questions (by tetrachoric correlation):")
    print("   " + "-" * 70)
    
    for i, (idx, row) in enumerate(suspicious.iterrows(), 1):
        # Get question text (truncated)
        if "input.text" in row:
            question = str(row["input.text"])[:60] + "..."
        else:
            question = f"Question {idx}"
        
        print(f"   {i:2d}. tetrachoric={row['tetrachoric']:+.3f}, "
              f"scalability={row['scalability_coeff']:+.3f}, "
              f"item_total={row['item_total_corr']:+.3f}")
        print(f"       Q: {question}")
        print()

    # =========================================================================
    # Step 6: Show voting results
    # =========================================================================
    print("\n🗳️  Step 6: Voting results (flagged as potentially invalid)...")
    
    for vote_type in VOTES:
        flagged_count = results[vote_type].sum()
        flagged_pct = 100 * flagged_count / len(results)
        print(f"   {vote_type:15s}: {flagged_count:4d} questions flagged ({flagged_pct:.1f}%)")

    # =========================================================================
    # Step 7: Save results
    # =========================================================================
    print("\n💾 Step 7: Saving results...")
    
    output_dir = Path("result") / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset_name}_example.csv"
    
    results.to_csv(output_path)
    print(f"   Results saved to: {output_path}")

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("✅ Analysis Complete!")
    print("=" * 60)
    print(f"""
Next steps:
1. Review the flagged questions manually
2. Use the LLM judge for automated validation:
   python scripts/run_llm_judge.py --dataset gsm --api openai --model gpt-4o

3. Run sensitivity analyses:
   python scripts/run_analysis.py --dataset gsm --inspect testtaker_num

For more details, see the README.md
""")


if __name__ == "__main__":
    main()
