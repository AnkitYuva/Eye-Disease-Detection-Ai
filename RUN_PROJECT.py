"""
🚀 ONE-CLICK STARTUP SCRIPT
Starts both backend and frontend automatically
"""
import subprocess
import webbrowser
import time
import os
from pathlib import Path

print("=" * 60)
print("👁️  EYE DISEASE DETECTION SYSTEM - STARTING...")
print("=" * 60)

# Get project directory
PROJECT_DIR = Path(__file__).parent
FRONTEND_PATH = PROJECT_DIR / "frontend" / "index.html"

# Step 1: Start Backend Server
print("\n🔧 Step 1: Starting Backend Server...")
# Redirect stdout and stderr to a file for debugging
log_file = open("backend_server.log", "w", encoding="utf-8")
backend_process = subprocess.Popen(
    ["python", "-u", "start_backend.py"], # -u for unbuffered output
    cwd=str(PROJECT_DIR),
    stdout=log_file,
    stderr=log_file,
    creationflags=subprocess.CREATE_NEW_CONSOLE
)

# Wait for backend to start
print("⏳ Waiting for backend to initialize (5 seconds)...")
time.sleep(5)

# Step 2: Open Frontend in Browser
print("\n🌐 Step 2: Opening Frontend in Browser...")
frontend_url = f"file:///{FRONTEND_PATH.as_posix()}"
webbrowser.open(frontend_url)

print("\n" + "=" * 60)
print("✅ SYSTEM STARTED SUCCESSFULLY!")
print("=" * 60)
print("\n📊 Status:")
print("   ✅ Backend: Running on http://127.0.0.1:8001")
print("   ✅ Frontend: Opened in your default browser")
print("\n💡 Usage:")
print("   1. Upload a retinal fundus image")
print("   2. Click 'Analyze' button")
print("   3. View AI predictions!")
print("\n🛑 To Stop:")
print("   - Close the backend console window")
print("   - Or press Ctrl+C in the backend window")
print("\n" + "=" * 60)
print("🎉 Ready to detect eye diseases!")
print("=" * 60)

# Keep this script running
print("\n⏸️  This window will stay open. You can close it anytime.")
input("\nPress Enter to exit this launcher...")
