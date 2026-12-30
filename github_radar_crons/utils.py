from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import torch
model = SentenceTransformer('Linq-AI-Research/Linq-Embed-Mistral')
tokenizer = model.tokenizer

def count_tokens(text):
    # Load the tokenizer
    tokenizer = model.tokenizer

    # Tokenize the text
    tokens = tokenizer.encode(text, add_special_tokens=True)  # Includes [CLS] and [SEP] tokens

    # Return the token count
    return len(tokens)

def split_into_chunks(text, max_tokens=512):
    tokens = tokenizer.encode(text, add_special_tokens=True)
    # Split tokens into chunks
    return [tokens[i:i + max_tokens] for i in range(0, len(tokens), max_tokens)]

# Function to encode text chunks and get embeddings
def convertToVector(text, max_tokens=512):
    chunks = split_into_chunks(text, max_tokens)
    embeddings = []
    
    for chunk in chunks:
        # Decode the chunk back to text
        chunk_text = tokenizer.decode(chunk)
        
        # Tokenize the chunk
        inputs = tokenizer(chunk_text, return_tensors="pt", truncation=True, max_length=max_tokens)
        
        # Get the model's output (embeddings)
        with torch.no_grad():  # Disable gradients for faster inference
            outputs = model(**inputs)
        
        # Extract the embeddings (last hidden state of the model)
        embeddings.append(outputs.last_hidden_state.mean(dim=1).squeeze().numpy())  # Averaging over tokens
    
    return embeddings

def convertToVector(text):
    try:
        vec = model.encode([text], convert_to_tensor=True)
        return vec.cpu().numpy().reshape(1, -1)  
    except Exception as e:
        print(f"Error computing similarity: {e}")
        return 0.0