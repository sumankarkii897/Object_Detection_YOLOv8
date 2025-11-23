import requests
import os

# Unsplash API Access Key
ACCESS_KEY = ''  # Replace with your key

# Function to download images
def download_unsplash_images(query, num_images=5, save_dir='downloads'):
    url = "https://api.unsplash.com/search/photos"
    
    headers = {
        "Accept-Version": "v1",
        "Authorization": f"Client-ID {ACCESS_KEY}"
    }

    params = {
        "query": query,
        "per_page": num_images
    }

    # Create directory if not exists
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    response = requests.get(url, headers=headers, params=params)
    data = response.json()

    for idx, result in enumerate(data['results']):
        image_url = result['urls']['regular']
        image_data = requests.get(image_url).content

        with open(os.path.join(save_dir, f"{query}_{idx+1}.jpg"), 'wb') as f:
            f.write(image_data)
            print(f"Downloaded: {query}_{idx+1}.jpg")

# Example usage
items=['dog','cat', 'elephant', 'smartphone', 'human']
for item in items: 
    download_unsplash_images(item,num_images=15)