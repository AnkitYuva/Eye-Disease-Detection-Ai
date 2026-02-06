"""
🚀 Quick Start Script for Advanced Eye Disease Detection

This script guides you through the complete setup and training process.
"""

import subprocess
import sys
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60 + "\n")

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"▶️  {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} - Complete!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - Failed!")
        print(f"Error: {e.stderr}")
        return False

def check_file_exists(filepath, description):
    """Check if a file exists"""
    if Path(filepath).exists():
        print(f"✅ {description} - Found")
        return True
    else:
        print(f"⚠️  {description} - Not found")
        return False

def main():
    """Main quick start flow"""
    
    print_header("🎯 Advanced Eye Disease Detection - Quick Start")
    
    print("This script will guide you through:")
    print("  1. Installing dependencies")
    print("  2. Setting up Kaggle API")
    print("  3. Downloading VietAI dataset")
    print("  4. Exploring the dataset")
    print("  5. Training the advanced model")
    print()
    
    input("Press Enter to continue...")
    
    # Step 1: Install Dependencies
    print_header("Step 1: Installing Dependencies")
    
    print("Required packages:")
    print("  - PyTorch (deep learning)")
    print("  - timm (EfficientNet models)")
    print("  - albumentations (augmentation)")
    print("  - kaggle (dataset download)")
    print("  - scikit-learn, matplotlib, seaborn")
    print()
    
    install = input("Install dependencies now? (y/n): ").lower()
    
    if install == 'y':
        if not run_command(
            "pip install -r requirements_advanced.txt",
            "Installing dependencies"
        ):
            print("\n⚠️  Installation failed. Please install manually:")
            print("   pip install -r requirements_advanced.txt")
            return
    else:
        print("⏭️  Skipping installation. Make sure dependencies are installed!")
    
    # Step 2: Kaggle API Setup
    print_header("Step 2: Kaggle API Setup")
    
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    
    if check_file_exists(kaggle_json, "Kaggle API credentials"):
        print("✅ Kaggle API is configured!")
    else:
        print("\n📖 Kaggle API not configured. Please follow these steps:")
        print("   1. Go to https://www.kaggle.com")
        print("   2. Sign in and go to Account settings")
        print("   3. Scroll to API section and click 'Create New API Token'")
        print("   4. Move kaggle.json to:", kaggle_json.parent)
        print()
        print("📄 Detailed instructions: kaggle_setup.md")
        print()
        
        configured = input("Have you configured Kaggle API? (y/n): ").lower()
        
        if configured != 'y':
            print("\n⚠️  Please configure Kaggle API before continuing.")
            print("   See: kaggle_setup.md")
            return
    
    # Step 3: Download Dataset
    print_header("Step 3: Download VietAI Dataset")
    
    dataset_dir = Path("VietAI_Dataset/processed")
    
    if check_file_exists(dataset_dir, "VietAI dataset"):
        print("✅ Dataset already downloaded!")
        skip_download = input("Skip download? (y/n): ").lower()
        
        if skip_download != 'y':
            run_command("python download_vietai_dataset.py", "Downloading dataset")
    else:
        print("\n📥 Downloading VietAI dataset (~2GB)...")
        print("   This may take 10-30 minutes depending on your connection.")
        print()
        
        download = input("Start download now? (y/n): ").lower()
        
        if download == 'y':
            if not run_command("python download_vietai_dataset.py", "Downloading and organizing dataset"):
                print("\n⚠️  Dataset download failed.")
                print("   Please check:")
                print("   - Kaggle API is configured correctly")
                print("   - You've accepted competition rules at:")
                print("     https://www.kaggle.com/c/vietai-advance-retinal-disease-detection-2020")
                return
        else:
            print("⏭️  Skipping download. Run manually: python download_vietai_dataset.py")
            return
    
    # Step 4: Explore Dataset (Optional)
    print_header("Step 4: Explore Dataset (Optional)")
    
    print("Generate visualizations and statistics?")
    print("  - Disease distribution charts")
    print("  - Multi-label analysis")
    print("  - Sample image displays")
    print("  - Comprehensive EDA report")
    print()
    
    explore = input("Explore dataset? (y/n): ").lower()
    
    if explore == 'y':
        run_command("python dataset_explorer.py", "Generating dataset visualizations")
    else:
        print("⏭️  Skipping exploration. Run manually: python dataset_explorer.py")
    
    # Step 5: Test Preprocessing (Optional)
    print_header("Step 5: Test Preprocessing (Optional)")
    
    print("Test preprocessing methods on sample images?")
    print("  Creates comparison of: basic, crop, ben_graham, green_enhanced, full")
    print()
    
    test_preprocess = input("Test preprocessing? (y/n): ").lower()
    
    if test_preprocess == 'y':
        run_command("python preprocessing/advanced_preprocess.py", "Testing preprocessing methods")
    else:
        print("⏭️  Skipping preprocessing test.")
    
    # Step 6: Train Model
    print_header("Step 6: Train Advanced Model")
    
    print("⚠️  IMPORTANT: Training Configuration")
    print()
    print("Default settings (in train_advanced_model.py):")
    print("  - Model: EfficientNet-B3")
    print("  - Image Size: 300x300")
    print("  - Batch Size: 16")
    print("  - Epochs: 30")
    print("  - Augmentation: Medium")
    print()
    print("Expected training time:")
    print("  - CPU: 8-12 hours ⏰")
    print("  - GPU (GTX 1660): 2-3 hours ⚡")
    print("  - GPU (RTX 3060): 1-2 hours ⚡⚡")
    print()
    print("💡 To modify settings, edit train_advanced_model.py (Config class)")
    print()
    
    train = input("Start training now? (y/n): ").lower()
    
    if train == 'y':
        print("\n🔥 Starting training...")
        print("   This will take a while. You can monitor progress in the terminal.")
        print("   Model will be saved to: advanced_models/best_model.pth")
        print()
        
        run_command("python train_advanced_model.py", "Training advanced model")
    else:
        print("\n⏭️  Skipping training. Run manually when ready:")
        print("   python train_advanced_model.py")
    
    # Final Summary
    print_header("✅ Setup Complete!")
    
    print("📁 Project Structure:")
    print("   VietAI_Dataset/          - Downloaded dataset")
    print("   preprocessing/           - Preprocessing modules")
    print("   models/                  - Model architectures")
    print("   advanced_models/         - Trained models (after training)")
    print()
    print("📚 Documentation:")
    print("   ADVANCED_README.md       - Complete guide")
    print("   kaggle_setup.md          - Kaggle API setup")
    print("   implementation_plan.md   - Technical details")
    print()
    print("🎯 Next Steps:")
    
    if not Path("advanced_models/best_model.pth").exists():
        print("   1. Train the model: python train_advanced_model.py")
        print("   2. Integrate with backend (update backend/model.py)")
        print("   3. Test through frontend")
    else:
        print("   1. ✅ Model trained!")
        print("   2. Integrate with backend (update backend/model.py)")
        print("   3. Test through frontend")
    
    print()
    print("=" * 60)
    print("🎉 Thank you for using Advanced Eye Disease Detection!")
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user.")
        print("   You can run this script again anytime: python quick_start_advanced.py")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("   Please check the error and try again.")
