"""
🔑 Automated Kaggle API Setup Helper

This script helps you set up Kaggle API credentials automatically.
"""

import os
from pathlib import Path
import json
import webbrowser

def setup_kaggle_api():
    """Interactive Kaggle API setup"""
    
    print("=" * 60)
    print("🔑 Kaggle API Setup Helper")
    print("=" * 60)
    print()
    
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    # Check if already configured
    if kaggle_json.exists():
        print("✅ Kaggle API is already configured!")
        print(f"   Location: {kaggle_json}")
        
        # Verify it's valid JSON
        try:
            with open(kaggle_json) as f:
                data = json.load(f)
                if 'username' in data and 'key' in data:
                    print(f"   Username: {data['username']}")
                    print()
                    print("✅ Configuration looks good!")
                    return True
        except:
            print("⚠️  File exists but may be corrupted")
    
    print("❌ Kaggle API is NOT configured")
    print()
    print("=" * 60)
    print("📋 Setup Instructions")
    print("=" * 60)
    print()
    print("Step 1: Get Your Kaggle API Token")
    print("  1. I'll open Kaggle in your browser")
    print("  2. Sign in to Kaggle (if not already)")
    print("  3. Go to Settings → Account")
    print("  4. Scroll to 'API' section")
    print("  5. Click 'Create New API Token'")
    print("  6. File 'kaggle.json' will download")
    print()
    
    input("Press Enter to open Kaggle in your browser...")
    
    # Open Kaggle settings
    webbrowser.open("https://www.kaggle.com/settings/account")
    
    print()
    print("✅ Opened Kaggle in your browser")
    print()
    print("=" * 60)
    print("⏳ Waiting for you to download kaggle.json...")
    print("=" * 60)
    print()
    
    input("Press Enter AFTER you've downloaded kaggle.json...")
    
    # Check common download locations
    print()
    print("🔍 Looking for kaggle.json...")
    
    download_locations = [
        Path.home() / "Downloads" / "kaggle.json",
        Path.home() / "Desktop" / "kaggle.json",
        Path.cwd() / "kaggle.json"
    ]
    
    found_path = None
    for location in download_locations:
        if location.exists():
            print(f"✅ Found: {location}")
            found_path = location
            break
    
    if not found_path:
        print("❌ kaggle.json not found in common locations")
        print()
        print("Please manually:")
        print(f"  1. Create folder: {kaggle_dir}")
        print(f"  2. Move kaggle.json to: {kaggle_json}")
        print()
        print("Or specify the path:")
        custom_path = input("Enter full path to kaggle.json (or press Enter to skip): ").strip()
        
        if custom_path:
            found_path = Path(custom_path)
            if not found_path.exists():
                print(f"❌ File not found: {found_path}")
                return False
    
    if found_path:
        # Create .kaggle directory
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy file
        import shutil
        shutil.copy(found_path, kaggle_json)
        
        print()
        print("=" * 60)
        print("✅ Kaggle API Configured Successfully!")
        print("=" * 60)
        print(f"Location: {kaggle_json}")
        print()
        
        # Verify
        try:
            with open(kaggle_json) as f:
                data = json.load(f)
                print(f"Username: {data.get('username', 'N/A')}")
        except:
            pass
        
        print()
        print("🎯 Next Step: Accept Competition Rules")
        print()
        print("Opening VietAI competition page...")
        
        input("Press Enter to continue...")
        
        webbrowser.open("https://www.kaggle.com/c/vietai-advance-retinal-disease-detection-2020")
        
        print()
        print("✅ Opened competition page")
        print()
        print("Please:")
        print("  1. Click 'Join Competition' or 'I Understand and Accept'")
        print("  2. Accept the rules")
        print()
        
        input("Press Enter AFTER accepting the rules...")
        
        print()
        print("=" * 60)
        print("🎉 Setup Complete!")
        print("=" * 60)
        print()
        print("You can now download the VietAI dataset!")
        print()
        
        return True
    
    return False

if __name__ == "__main__":
    try:
        success = setup_kaggle_api()
        
        if success:
            print("✅ Ready to download VietAI dataset")
            print()
            print("Next steps:")
            print("  1. Run: python download_vietai_dataset.py")
            print("  2. Or: python automated_setup.py")
        else:
            print("⚠️  Setup incomplete")
            print()
            print("See KAGGLE_QUICK_SETUP.md for manual instructions")
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup cancelled")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nSee KAGGLE_QUICK_SETUP.md for manual instructions")
