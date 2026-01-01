"""
Simple test script for the Speech-to-Text Translator API
"""
import requests
import sys

API_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint"""
    print("Testing /health endpoint...")
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_translate(audio_file, target_language="english"):
    """Test translate endpoint"""
    print(f"\nTesting /translate endpoint with {audio_file}...")
    print(f"Target language: {target_language}")
    
    try:
        with open(audio_file, "rb") as f:
            files = {"audio": (audio_file, f, "audio/wav")}
            data = {"target_language": target_language}
            
            response = requests.post(
                f"{API_URL}/translate",
                files=files,
                data=data
            )
        
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("\n=== Results ===")
            print(f"Original Text: {result.get('original_text')}")
            print(f"Translated Text: {result.get('translated_text')}")
            print(f"Source Language: {result.get('source_language')}")
            print(f"Target Language: {result.get('target_language')}")
            return True
        else:
            print(f"Error: {response.text}")
            return False
    except FileNotFoundError:
        print(f"Error: Audio file not found: {audio_file}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("Speech-to-Text Translator API Test")
    print("=" * 50)
    
    # Test health
    if not test_health():
        print("\n❌ Health check failed. Make sure the server is running.")
        print("Start the server with: python app.py")
        sys.exit(1)
    
    # Test translate if audio file provided
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        target_language = sys.argv[2] if len(sys.argv) > 2 else "english"
        test_translate(audio_file, target_language)
    else:
        print("\nUsage: python test_api.py <audio_file> [target_language]")
        print("Example: python test_api.py audio.wav english")
        print("Example: python test_api.py audio.wav hindi")

