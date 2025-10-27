import requests
from PIL import Image
from io import BytesIO
from config import HF_API_KEY  # Your Hugging Face key in config.py

# Define the API endpoint as a constant
API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-3-medium-diffusers"

def generate_image_from_text(prompt: str) -> Image.Image:
    """Generate an image from a text prompt using the Hugging Face API."""
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": prompt}

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()  # Raise error for bad HTTP responses

        # Check if response contains an image
        if "image" in response.headers.get("Content-Type", ""):
            image = Image.open(BytesIO(response.content))
            return image
        else:
            print("❌ The response did not contain an image.")
            print("Response content:", response.text)
            return None

    except requests.exceptions.RequestException as e:
        print(f"⚠️ Error generating image: {e}")
        return None


def main():
    print("🎨 Welcome to the Text-to-Image Generator!")
    print("Type 'exit' to quit the program.\n")

    while True:
        prompt = input("Enter a description for the image you want to generate:\n> ").strip()
        if prompt.lower() == "exit":
            print("👋 Goodbye!")
            break

        print("\n🧠 Generating image... Please wait.\n")
        image = generate_image_from_text(prompt)

        if image:
            image.show()
            save_option = input("Do you want to save this image? (yes/no): ").strip().lower()
            if save_option == "yes":
                file_name = input("Enter a name for the image file (without extension): ").strip() or "generated_image"
                # Clean the filename to be safe
                file_name = "".join(c for c in file_name if c.isalnum() or c in ("_", "-")).rstrip()
                image.save(f"{file_name}.png")
                print(f"✅ Image saved as {file_name}.png\n")
        else:
            print("⚠️ Failed to generate an image. Try another prompt.\n")


if __name__ == "__main__":
    main()
