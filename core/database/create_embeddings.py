from cohere import ClientV2
from dotenv import load_dotenv
import os
import time
import numpy as np
import pandas as pd

load_dotenv()

def create_embeddings(all_chunks, chunk_metadata):
    co = ClientV2(api_key=os.getenv('COHERE_API_KEY'))

    batch_size=15
    wait_time=15


    all_embeddings = []
    num_batches = (len(all_chunks) + batch_size - 1)//batch_size

    print(f"Generating embeddings for {len(all_chunks)} chunks...")
    print(f"This will take approximately {(num_batches * wait_time) / 60:.0f} minutes")

    for batch_idx in range(num_batches):
        start_idx = batch_idx + batch_size
        end_idx = min(start_idx + batch_size, len(all_chunks))
        batch = all_chunks[start_idx:end_idx]

        try:
            response = co.embed(
                texts = batch,
                model= "embed-v4.0",
                input_type='search_document',
                embedding_types=['float'],
            )
            batch_embeddings = response.embeddings.float_
            if batch_embeddings is not None:
                all_embeddings.extend(batch_embeddings)

            if(batch_idx + 1) % 10 ==0:
                print(f"  Progress: {batch_idx + 1}/{num_batches} batches")

            if batch_idx < num_batches - 1 :
                time.sleep(wait_time)
        except Exception as e:
            print(f"  Hit rate limit or error: {e}")
            print(f"  Waiting 60 seconds before retry...")
            time.sleep(60)

            response = co.embed(
            texts=batch,
            model='embed-v4.0',
            input_type='search_document',
            embedding_types=['float']
            )
            batch_embeddings = response.embeddings.float_
            if batch_embeddings is not None:
                all_embeddings.extend(batch_embeddings)

            if batch_idx < num_batches - 1:
                time.sleep(wait_time)
    if len(all_embeddings) != len(all_chunks):
        raise ValueError("Embedding count does not match chunk count.")

    embedding_dim = len(all_embeddings[0])
    if any(len(e) != embedding_dim for e in all_embeddings):
        raise ValueError("Inconsistent embedding dimensions detected.")

    print(f"\nGenerated {len(all_embeddings)} embeddings")
    print(f"Embedding dimension: {embedding_dim}")

    ### Save embeddings
    embeddings_array = np.array(all_embeddings)
    np.save('/dummy_data/chunk_embeddings.npy', embeddings_array)

    ### Save metadata (includes chunk_id)
    pd.DataFrame(chunk_metadata).to_csv('chunk_metadata.csv', index=False)

    print("Saved to chunk_embeddings.npy and chunk_metadata.csv")
