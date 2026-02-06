import requests
import time

def check_server():
    url = "http://127.0.0.1:8001/health"
    print(f"Checking backend at {url}...")
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            print("✅ Backend is reachable!")
            print(f"Response: {response.json()}")
        else:
            print(f"❌ Backend returned status code: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("❌ Failed to connect to backend. Is it running?")
    except Exception as e:
        print(f"❌ Error during check: {e}")

if __name__ == "__main__":
    check_server()
