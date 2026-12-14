# RAG Chat

A single-file, fully local app for chatting with your own documents. It uses retrieval-augmented generation (RAG) with a local Phi-3 model running through llama.cpp, a FAISS vector index, and a Gradio web interface.

# Features
- Conversational RAG: follow-up questions are rewritten into standalone questions so retrieval still works ("what are the variations?" becomes a full question).
- Sliding-window memory: the last few exchanges are kept as context.
- Live document upload: add .md, .txt and .pdf files from the Documents tab; they are chunked, embedded and indexed immediately.
- Persistent index: the FAISS index is saved to ./faiss_index and reloaded on the next start.
- Source display: each answer shows the rewritten search query and the files the answer was drawn from.
- Web images (optional): ask for a picture, diagram or illustration and the app fetches images from Wikimedia Commons (falling back to DuckDuckGo) and shows them in the chat.
# Performance: use a GPU

The app runs on CPU, but it is much faster on a GPU. Token generation with the LLM is the slowest step, and offloading the model to a GPU speeds it up dramatically, which makes streaming answers feel responsive instead of sluggish.

The app already sets n_gpu_layers=-1, which offloads all model layers to the GPU when your llama-cpp-python build supports it. For this to work you need a GPU-enabled build, for example for NVIDIA GPUs with CUDA:
