from dotenv import load_dotenv
import os
from google import genai

# Load .env file
load_dotenv()

# Read API Key
api_key = os.getenv("GOOGLE_API_KEY")

print("API Key Loaded:", api_key is not None)

# Create Gemini client
client = genai.Client(api_key=api_key)

print("\nAvailable Models:\n")

# Print all available models
for model in client.models.list():
    print(model.name)