#!/usr/bin/env python3
"""
Script to verify the contents of the generated Excel file.
"""

import pandas as pd
import os


def verify_excel_file(excel_file):
    """Verify the contents of the Excel file."""
    if not os.path.exists(excel_file):
        print(f"Error: Excel file not found: {excel_file}")
        return
    
    print(f"Verifying Excel file: {excel_file}")
    print("=" * 50)
    
    # Read all sheets
    excel_data = pd.read_excel(excel_file, sheet_name=None)
    
    for sheet_name, df in excel_data.items():
        print(f"\nSheet: {sheet_name}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        if sheet_name == 'Celebrity_Statistics':
            print(f"\nFirst 10 rows:")
            print(df.head(10))
            
            print(f"\nLast 10 rows:")
            print(df.tail(10))
            
            # Check for excluded IDs
            excluded_ids = [
                4126, 7904, 8656, 9319, 9149, 3321, 8968, 2820, 3227, 202181, 
                202159, 202173, 202178, 3782, 8722, 3401, 164537, 2880, 3745, 
                3699, 9152, 9256, 2463, 2562, 3431, 1499, 8045, 10173, 2522, 
                228, 5239, 2425, 4304, 5260, 2837, 1158, 3699, 6098, 6568, 
                9151, 800
            ]
            
            found_excluded = df[df['celebrity_id'].isin(excluded_ids)]
            if len(found_excluded) > 0:
                print(f"\nWARNING: Found {len(found_excluded)} excluded IDs in the data:")
                print(found_excluded['celebrity_id'].tolist())
            else:
                print(f"\n[SUCCESS] All excluded IDs successfully filtered out")
        
        elif sheet_name == 'Summary':
            print(f"\nSummary data:")
            print(df)
        
        elif sheet_name == 'Top_20_Celebrities':
            print(f"\nTop 20 celebrities by image count:")
            print(df)


if __name__ == "__main__":
    verify_excel_file("celebrity_statistics.xlsx")
