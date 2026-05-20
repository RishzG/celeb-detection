#!/usr/bin/env python3
"""
Script to create an Excel file with celebrity statistics from CelebA dataset.
Counts images per celebrity ID and includes a sample image for each celebrity.
Excludes specified celebrity IDs.
"""

import pandas as pd
import os
import random
from pathlib import Path
import argparse
from PIL import Image
from openpyxl import Workbook
from openpyxl.drawing import image as xl_image
from openpyxl.utils import get_column_letter
import io


def load_identity_data(identity_file):
    """Load the identity_CelebA.csv file."""
    print(f"Loading identity data from {identity_file}...")
    df = pd.read_csv(identity_file)
    print(f"Loaded {len(df)} image-identity pairs")
    return df


def get_excluded_ids():
    """Return the list of celebrity IDs to exclude."""
    excluded_ids = [
        4126, 7904, 8656, 9319, 9149, 3321, 8968, 2820, 3227, 202181, 
        202159, 202173, 202178, 3782, 8722, 3401, 164537, 2880, 3745, 
        3699, 9152, 9256, 2463, 2562, 3431, 1499, 8045, 10173, 2522, 
        228, 5239, 2425, 4304, 5260, 2837, 1158, 3699, 6098, 6568, 
        9151, 800
    ]
    return set(excluded_ids)


def count_images_per_celebrity(df, excluded_ids):
    """Count images per celebrity ID, excluding specified IDs."""
    print("Counting images per celebrity...")
    
    # Filter out excluded IDs
    df_filtered = df[~df['identity'].isin(excluded_ids)]
    print(f"After filtering excluded IDs: {len(df_filtered)} images remaining")
    
    # Count images per celebrity
    celebrity_counts = df_filtered['identity'].value_counts().reset_index()
    celebrity_counts.columns = ['celebrity_id', 'image_count']
    celebrity_counts = celebrity_counts.sort_values('celebrity_id')
    
    print(f"Found {len(celebrity_counts)} unique celebrities")
    return df_filtered, celebrity_counts


def get_sample_images(df_filtered, celebrity_counts, image_dir):
    """Get a sample image for each celebrity."""
    print("Selecting sample images for each celebrity...")
    
    sample_images = []
    
    for _, row in celebrity_counts.iterrows():
        celebrity_id = row['celebrity_id']
        
        # Get all images for this celebrity
        celebrity_images = df_filtered[df_filtered['identity'] == celebrity_id]['image_id'].tolist()
        
        # Randomly select one image
        sample_image = random.choice(celebrity_images)
        
        # Check if the image file exists
        image_path = os.path.join(image_dir, sample_image)
        if os.path.exists(image_path):
            sample_images.append(sample_image)
        else:
            print(f"Warning: Sample image {sample_image} not found for celebrity {celebrity_id}")
            sample_images.append("Image not found")
    
    return sample_images


def resize_image_for_excel(image_path, max_width=100, max_height=100):
    """Resize image to fit Excel cell appropriately."""
    try:
        with Image.open(image_path) as img:
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Calculate new size maintaining aspect ratio
            img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            
            # Save to bytes
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            
            return img_bytes
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None


def create_excel_file_with_images(celebrity_counts, sample_images, image_dir, output_file, max_rows=100):
    """Create the Excel file with embedded celebrity images."""
    print(f"Creating Excel file with embedded images: {output_file}")
    
    # Limit the number of rows to avoid creating an extremely large file
    if len(celebrity_counts) > max_rows:
        print(f"Limiting to first {max_rows} celebrities to keep file size manageable")
        celebrity_counts = celebrity_counts.head(max_rows)
        sample_images = sample_images[:max_rows]
    
    # Add some statistics
    total_images = celebrity_counts['image_count'].sum()
    total_celebrities = len(celebrity_counts)
    avg_images_per_celebrity = total_images / total_celebrities
    
    print(f"\nStatistics:")
    print(f"Total celebrities (in Excel): {total_celebrities}")
    print(f"Total images: {total_images}")
    print(f"Average images per celebrity: {avg_images_per_celebrity:.2f}")
    print(f"Min images per celebrity: {celebrity_counts['image_count'].min()}")
    print(f"Max images per celebrity: {celebrity_counts['image_count'].max()}")
    
    # Create workbook
    wb = Workbook()
    
    # Remove default sheet
    wb.remove(wb.active)
    
    # Create main data sheet
    ws_main = wb.create_sheet("Celebrity_Statistics")
    
    # Add headers
    ws_main['A1'] = 'Celebrity ID'
    ws_main['B1'] = 'Image Count'
    ws_main['C1'] = 'Sample Image'
    
    # Set column widths
    ws_main.column_dimensions['A'].width = 15
    ws_main.column_dimensions['B'].width = 15
    ws_main.column_dimensions['C'].width = 20
    
    # Set row heights for image cells
    for row in range(2, total_celebrities + 2):
        ws_main.row_dimensions[row].height = 80
    
    print("Embedding images...")
    # Add data and images
    for i, (_, row) in enumerate(celebrity_counts.iterrows()):
        celebrity_id = row['celebrity_id']
        image_count = row['image_count']
        sample_image = sample_images[i]
        
        # Add data
        ws_main[f'A{i+2}'] = celebrity_id
        ws_main[f'B{i+2}'] = image_count
        
        # Add image if it exists
        image_path = os.path.join(image_dir, sample_image)
        if os.path.exists(image_path):
            try:
                # Resize image
                img_bytes = resize_image_for_excel(image_path, max_width=80, max_height=80)
                if img_bytes:
                    # Create image object
                    img = xl_image.Image(img_bytes)
                    img.width = 80
                    img.height = 80
                    
                    # Position image in cell
                    img.anchor = f'C{i+2}'
                    ws_main.add_image(img)
                    
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{total_celebrities} images...")
            except Exception as e:
                print(f"Error adding image {sample_image}: {e}")
                ws_main[f'C{i+2}'] = f"Error: {sample_image}"
        else:
            ws_main[f'C{i+2}'] = f"Not found: {sample_image}"
    
    # Create summary sheet
    ws_summary = wb.create_sheet("Summary")
    summary_data = [
        ['Metric', 'Value'],
        ['Total Celebrities (in Excel)', total_celebrities],
        ['Total Images', total_images],
        ['Average Images per Celebrity', f"{avg_images_per_celebrity:.2f}"],
        ['Min Images per Celebrity', celebrity_counts['image_count'].min()],
        ['Max Images per Celebrity', celebrity_counts['image_count'].max()]
    ]
    
    for row_data in summary_data:
        ws_summary.append(row_data)
    
    # Create top 20 sheet
    ws_top20 = wb.create_sheet("Top_20_Celebrities")
    top_20 = celebrity_counts.nlargest(20, 'image_count')
    
    # Add headers
    ws_top20['A1'] = 'Celebrity ID'
    ws_top20['B1'] = 'Image Count'
    ws_top20['C1'] = 'Sample Image'
    
    # Set column widths
    ws_top20.column_dimensions['A'].width = 15
    ws_top20.column_dimensions['B'].width = 15
    ws_top20.column_dimensions['C'].width = 20
    
    # Set row heights for image cells
    for row in range(2, 22):
        ws_top20.row_dimensions[row].height = 80
    
    # Add top 20 data with images
    for i, (_, row) in enumerate(top_20.iterrows()):
        celebrity_id = row['celebrity_id']
        image_count = row['image_count']
        
        # Find the sample image for this celebrity
        sample_image = None
        for j, (_, celeb_row) in enumerate(celebrity_counts.iterrows()):
            if celeb_row['celebrity_id'] == celebrity_id:
                sample_image = sample_images[j]
                break
        
        # Add data
        ws_top20[f'A{i+2}'] = celebrity_id
        ws_top20[f'B{i+2}'] = image_count
        
        # Add image if it exists
        if sample_image:
            image_path = os.path.join(image_dir, sample_image)
            if os.path.exists(image_path):
                try:
                    img_bytes = resize_image_for_excel(image_path, max_width=80, max_height=80)
                    if img_bytes:
                        img = xl_image.Image(img_bytes)
                        img.width = 80
                        img.height = 80
                        img.anchor = f'C{i+2}'
                        ws_top20.add_image(img)
                except Exception as e:
                    print(f"Error adding top 20 image {sample_image}: {e}")
                    ws_top20[f'C{i+2}'] = f"Error: {sample_image}"
            else:
                ws_top20[f'C{i+2}'] = f"Not found: {sample_image}"
    
    # Save the workbook
    wb.save(output_file)
    print(f"Excel file with embedded images created successfully: {output_file}")
    print(f"Note: File contains first {total_celebrities} celebrities with embedded images")


def main():
    parser = argparse.ArgumentParser(description='Create Excel file with celebrity statistics from CelebA dataset')
    parser.add_argument('--identity_file', default='data/raw/celeba/identity_CelebA.csv',
                       help='Path to identity_CelebA.csv file')
    parser.add_argument('--image_dir', default='data/raw/celeba/img_align_celeba',
                       help='Path to image directory')
    parser.add_argument('--output_file', default='celebrity_statistics.xlsx',
                       help='Output Excel file name')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducible sample selection')
    parser.add_argument('--max_rows', type=int, default=100,
                       help='Maximum number of celebrities to include in Excel (to keep file size manageable)')
    
    args = parser.parse_args()
    
    # Set random seed for reproducible results
    random.seed(args.seed)
    
    # Check if input files exist
    if not os.path.exists(args.identity_file):
        print(f"Error: Identity file not found: {args.identity_file}")
        return
    
    if not os.path.exists(args.image_dir):
        print(f"Error: Image directory not found: {args.image_dir}")
        return
    
    # Load data
    df = load_identity_data(args.identity_file)
    
    # Get excluded IDs
    excluded_ids = get_excluded_ids()
    print(f"Excluding {len(excluded_ids)} celebrity IDs")
    
    # Process data
    df_filtered, celebrity_counts = count_images_per_celebrity(df, excluded_ids)
    sample_images = get_sample_images(df_filtered, celebrity_counts, args.image_dir)
    
    # Create Excel file with embedded images
    create_excel_file_with_images(celebrity_counts, sample_images, args.image_dir, args.output_file, args.max_rows)


if __name__ == "__main__":
    main()
