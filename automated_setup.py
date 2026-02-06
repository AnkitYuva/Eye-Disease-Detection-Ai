"""
🤖 Fully Automated Setup and Training Script

This script automatically:
1. Checks and installs dependencies
2. Verifies Kaggle API setup
3. Downloads VietAI dataset
4. Trains EfficientNet-B3 model
5. Generates reports

NO USER INTERACTION REQUIRED
"""

import subprocess
import sys
import os
from pathlib import Path
import json
import time

class AutomatedSetup:
    """Fully automated setup and training"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.log_file = self.base_dir / "automated_setup.log"
        self.status_file = self.base_dir / "setup_status.json"
        self.status = {
            'dependencies': False,
            'kaggle_api': False,
            'dataset': False,
            'training': False,
            'errors': []
        }
    
    def log(self, message, level="INFO"):
        """Log message to file and console"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] [{level}] {message}"
        print(log_msg)
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + "\n")
    
    def save_status(self):
        """Save current status"""
        with open(self.status_file, 'w') as f:
            json.dump(self.status, f, indent=2)
    
    def run_command(self, cmd, description, check=True):
        """Run command and log output"""
        self.log(f"Running: {description}")
        self.log(f"Command: {cmd}")
        
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                check=check
            )
            
            if result.stdout:
                self.log(f"Output: {result.stdout[:500]}")
            
            if result.returncode == 0:
                self.log(f"✅ {description} - SUCCESS", "SUCCESS")
                return True
            else:
                self.log(f"⚠️ {description} - WARNING: {result.stderr[:200]}", "WARNING")
                return False
                
        except subprocess.CalledProcessError as e:
            self.log(f"❌ {description} - FAILED: {str(e)}", "ERROR")
            self.status['errors'].append(f"{description}: {str(e)}")
            return False
        except Exception as e:
            self.log(f"❌ {description} - ERROR: {str(e)}", "ERROR")
            self.status['errors'].append(f"{description}: {str(e)}")
            return False
    
    def check_dependencies(self):
        """Check and install dependencies"""
        self.log("=" * 60)
        self.log("STEP 1: Checking Dependencies")
        self.log("=" * 60)
        
        # Check if requirements file exists
        req_file = self.base_dir / "requirements_advanced.txt"
        if not req_file.exists():
            self.log("❌ requirements_advanced.txt not found", "ERROR")
            return False
        
        # Try to import key packages
        required_packages = [
            ('torch', 'PyTorch'),
            ('timm', 'timm'),
            ('albumentations', 'albumentations'),
            ('cv2', 'opencv-python'),
            ('sklearn', 'scikit-learn')
        ]
        
        missing = []
        for package, name in required_packages:
            try:
                __import__(package)
                self.log(f"✅ {name} is installed")
            except ImportError:
                self.log(f"⚠️ {name} is NOT installed")
                missing.append(name)
        
        if missing:
            self.log(f"Installing missing packages: {', '.join(missing)}")
            success = self.run_command(
                f"{sys.executable} -m pip install -r requirements_advanced.txt",
                "Installing dependencies",
                check=False
            )
            
            if not success:
                self.log("⚠️ Some packages may have failed to install, continuing anyway...", "WARNING")
        
        self.status['dependencies'] = True
        self.save_status()
        return True
    
    def check_kaggle_api(self):
        """Check Kaggle API configuration"""
        self.log("=" * 60)
        self.log("STEP 2: Checking Kaggle API")
        self.log("=" * 60)
        
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        
        if kaggle_json.exists():
            self.log("✅ Kaggle API credentials found")
            self.status['kaggle_api'] = True
            self.save_status()
            return True
        else:
            self.log("❌ Kaggle API credentials NOT found", "ERROR")
            self.log(f"Expected location: {kaggle_json}", "ERROR")
            self.log("Please configure Kaggle API before running this script", "ERROR")
            self.log("See: kaggle_setup.md for instructions", "ERROR")
            self.status['kaggle_api'] = False
            self.status['errors'].append("Kaggle API not configured")
            self.save_status()
            return False
    
    def download_dataset(self):
        """Download VietAI dataset"""
        self.log("=" * 60)
        self.log("STEP 3: Downloading VietAI Dataset")
        self.log("=" * 60)
        
        # Check if dataset already exists
        dataset_dir = self.base_dir / "VietAI_Dataset" / "processed"
        if dataset_dir.exists() and (dataset_dir / "train").exists():
            self.log("✅ Dataset already exists, skipping download")
            self.status['dataset'] = True
            self.save_status()
            return True
        
        # Run download script
        download_script = self.base_dir / "download_vietai_dataset.py"
        if not download_script.exists():
            self.log("❌ download_vietai_dataset.py not found", "ERROR")
            return False
        
        self.log("📥 Starting dataset download (this may take 10-30 minutes)...")
        success = self.run_command(
            f"{sys.executable} download_vietai_dataset.py",
            "Downloading VietAI dataset",
            check=False
        )
        
        if success and dataset_dir.exists():
            self.log("✅ Dataset downloaded successfully")
            self.status['dataset'] = True
            self.save_status()
            return True
        else:
            self.log("❌ Dataset download failed", "ERROR")
            self.status['errors'].append("Dataset download failed")
            return False
    
    def train_model(self):
        """Train EfficientNet-B3 model"""
        self.log("=" * 60)
        self.log("STEP 4: Training EfficientNet-B3 Model")
        self.log("=" * 60)
        
        # Check if training script exists
        train_script = self.base_dir / "train_advanced_model.py"
        if not train_script.exists():
            self.log("❌ train_advanced_model.py not found", "ERROR")
            return False
        
        # Check if dataset exists
        dataset_dir = self.base_dir / "VietAI_Dataset" / "processed"
        if not dataset_dir.exists():
            self.log("❌ Dataset not found, cannot train", "ERROR")
            return False
        
        self.log("🔥 Starting model training...")
        self.log("This will take 2-3 hours on GPU, 8-12 hours on CPU")
        self.log("You can monitor progress in the terminal")
        
        # Run training
        success = self.run_command(
            f"{sys.executable} train_advanced_model.py",
            "Training model",
            check=False
        )
        
        # Check if model was created
        model_path = self.base_dir / "advanced_models" / "best_model.pth"
        if model_path.exists():
            self.log("✅ Model trained successfully!")
            self.log(f"Model saved to: {model_path}")
            self.status['training'] = True
            self.save_status()
            return True
        else:
            if success:
                self.log("⚠️ Training completed but model file not found", "WARNING")
            else:
                self.log("❌ Model training failed", "ERROR")
            self.status['errors'].append("Model training failed or incomplete")
            return False
    
    def generate_report(self):
        """Generate final report"""
        self.log("=" * 60)
        self.log("GENERATING FINAL REPORT")
        self.log("=" * 60)
        
        report = []
        report.append("# 🎉 Automated Setup Complete!\n")
        report.append(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.append("## Status Summary\n")
        
        steps = [
            ("Dependencies Installation", self.status['dependencies']),
            ("Kaggle API Configuration", self.status['kaggle_api']),
            ("Dataset Download", self.status['dataset']),
            ("Model Training", self.status['training'])
        ]
        
        for step, status in steps:
            icon = "✅" if status else "❌"
            report.append(f"- {icon} {step}\n")
        
        if self.status['errors']:
            report.append("\n## Errors Encountered\n")
            for error in self.status['errors']:
                report.append(f"- ❌ {error}\n")
        
        report.append("\n## Next Steps\n")
        
        if self.status['training']:
            report.append("1. ✅ Model is trained and ready!\n")
            report.append("2. Check `advanced_models/best_model.pth`\n")
            report.append("3. Review `advanced_models/training_history.json`\n")
            report.append("4. Integrate with backend (`backend/model.py`)\n")
            report.append("5. Test through frontend\n")
        elif self.status['dataset']:
            report.append("1. ⚠️ Dataset is ready but training failed\n")
            report.append("2. Check the log file for errors\n")
            report.append("3. Try running: `python train_advanced_model.py`\n")
        elif self.status['kaggle_api']:
            report.append("1. ⚠️ Kaggle API is configured but dataset download failed\n")
            report.append("2. Try running: `python download_vietai_dataset.py`\n")
        else:
            report.append("1. ❌ Setup incomplete\n")
            report.append("2. Configure Kaggle API (see `kaggle_setup.md`)\n")
            report.append("3. Run this script again\n")
        
        report.append("\n## Files Created\n")
        report.append(f"- Log file: `{self.log_file}`\n")
        report.append(f"- Status file: `{self.status_file}`\n")
        
        if self.status['dataset']:
            report.append("- Dataset: `VietAI_Dataset/processed/`\n")
        
        if self.status['training']:
            report.append("- Model: `advanced_models/best_model.pth`\n")
            report.append("- History: `advanced_models/training_history.json`\n")
        
        report_text = "".join(report)
        
        # Save report
        report_file = self.base_dir / "AUTOMATED_SETUP_REPORT.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        self.log(report_text)
        self.log(f"Report saved to: {report_file}")
        
        return report_text
    
    def run(self):
        """Run complete automated setup"""
        self.log("=" * 60)
        self.log("🤖 FULLY AUTOMATED SETUP AND TRAINING")
        self.log("=" * 60)
        self.log(f"Base directory: {self.base_dir}")
        self.log(f"Log file: {self.log_file}")
        
        try:
            # Step 1: Dependencies
            if not self.check_dependencies():
                self.log("⚠️ Dependency check had issues, but continuing...", "WARNING")
            
            # Step 2: Kaggle API
            if not self.check_kaggle_api():
                self.log("❌ Cannot proceed without Kaggle API", "ERROR")
                self.generate_report()
                return False
            
            # Step 3: Dataset
            if not self.download_dataset():
                self.log("❌ Dataset download failed", "ERROR")
                self.generate_report()
                return False
            
            # Step 4: Training
            if not self.train_model():
                self.log("❌ Model training failed", "ERROR")
                self.generate_report()
                return False
            
            # Success!
            self.log("=" * 60)
            self.log("🎉 ALL STEPS COMPLETED SUCCESSFULLY!")
            self.log("=" * 60)
            
            self.generate_report()
            return True
            
        except KeyboardInterrupt:
            self.log("⚠️ Setup interrupted by user", "WARNING")
            self.generate_report()
            return False
        except Exception as e:
            self.log(f"❌ Unexpected error: {str(e)}", "ERROR")
            self.status['errors'].append(f"Unexpected error: {str(e)}")
            self.generate_report()
            return False

if __name__ == "__main__":
    print("🤖 Starting Fully Automated Setup...")
    print("This script will:")
    print("  1. Install dependencies")
    print("  2. Check Kaggle API")
    print("  3. Download VietAI dataset (~2GB, 10-30 min)")
    print("  4. Train EfficientNet-B3 model (2-12 hours)")
    print()
    print("⏰ Total time: 3-13 hours depending on your hardware")
    print("📝 Progress will be logged to: automated_setup.log")
    print()
    print("Starting in 3 seconds...")
    time.sleep(3)
    
    setup = AutomatedSetup()
    success = setup.run()
    
    if success:
        print("\n" + "=" * 60)
        print("✅ SETUP COMPLETE!")
        print("=" * 60)
        print("Check AUTOMATED_SETUP_REPORT.md for details")
        sys.exit(0)
    else:
        print("\n" + "=" * 60)
        print("⚠️ SETUP INCOMPLETE")
        print("=" * 60)
        print("Check automated_setup.log for details")
        sys.exit(1)
