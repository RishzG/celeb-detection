#!/usr/bin/env python3
"""
Script to copy all images of a specific celebrity to a new folder.
Creates a folder with format: images_<CelebrityID>
"""

import pandas as pd
import os
import shutil
import argparse
from pathlib import Path


def copy_celebrity_images(identity_file, image_dir, celebrity_id, output_base_dir="."):
    """Copy all images of a specific celebrity to a new folder."""
    
    print(f"Loading identity data from {identity_file}...")
    df = pd.read_csv(identity_file)
    
    # Filter images for the specific celebrity
    celebrity_images = df[df['identity'] == celebrity_id]
    
    if len(celebrity_images) == 0:
        print(f"No images found for celebrity ID {celebrity_id}")
        return
    
    print(f"Found {len(celebrity_images)} images for celebrity ID {celebrity_id}")
    
    # Create output directory
    output_dir = os.path.join(output_base_dir, f"images_{celebrity_id}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created output directory: {output_dir}")
    
    # Copy images
    copied_count = 0
    missing_count = 0
    
    for _, row in celebrity_images.iterrows():
        image_name = row['image_id']
        source_path = os.path.join(image_dir, image_name)
        dest_path = os.path.join(output_dir, image_name)
        
        if os.path.exists(source_path):
            try:
                shutil.copy2(source_path, dest_path)
                copied_count += 1
                if copied_count % 10 == 0:
                    print(f"Copied {copied_count}/{len(celebrity_images)} images...")
            except Exception as e:
                print(f"Error copying {image_name}: {e}")
        else:
            print(f"Warning: Image not found: {source_path}")
            missing_count += 1
    
    print(f"\nCopy completed!")
    print(f"Successfully copied: {copied_count} images")
    print(f"Missing images: {missing_count}")
    print(f"Output directory: {os.path.abspath(output_dir)}")
    
    # Create a summary file
    summary_file = os.path.join(output_dir, "summary.txt")
    with open(summary_file, 'w') as f:
        f.write(f"Celebrity ID: {celebrity_id}\n")
        f.write(f"Total images found in dataset: {len(celebrity_images)}\n")
        f.write(f"Successfully copied: {copied_count}\n")
        f.write(f"Missing images: {missing_count}\n")
        f.write(f"Copy date: {pd.Timestamp.now()}\n\n")
        f.write("Image list:\n")
        for _, row in celebrity_images.iterrows():
            f.write(f"{row['image_id']}\n")
    
    print(f"Summary saved to: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description='Copy all images of a specific celebrity to a new folder')
    parser.add_argument('celebrity_id', type=int, help='Celebrity ID to copy images for')
    parser.add_argument('--identity_file', default='data/raw/celeba/identity_CelebA.csv',
                       help='Path to identity_CelebA.csv file')
    parser.add_argument('--image_dir', default='data/raw/celeba/img_align_celeba',
                       help='Path to image directory')
    parser.add_argument('--output_dir', default='.',
                       help='Base directory for output folder (default: current directory)')
    
    args = parser.parse_args()
    
    # Check if input files exist
    if not os.path.exists(args.identity_file):
        print(f"Error: Identity file not found: {args.identity_file}")
        return
    
    if not os.path.exists(args.image_dir):
        print(f"Error: Image directory not found: {args.image_dir}")
        return
    
    # Copy images
    copy_celebrity_images(args.identity_file, args.image_dir, args.celebrity_id, args.output_dir)


if __name__ == "__main__":
    main()
