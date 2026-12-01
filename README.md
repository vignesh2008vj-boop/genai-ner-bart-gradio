# Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework
## NAME :Vignesh vj
## REG NUM : 212225230299
## AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART/BERT model (`dslim/bert-base-NER`) and deploying the application using the Gradio framework for user interaction and evaluation.

## PROBLEM STATEMENT:
Extracting structured information—such as names of people, organizations, and locations—from unstructured text is a fundamental task in Natural Language Processing (NLP). Raw outputs from transformer-based NER models often split words into sub-word tokens (e.g., `##ing`, `##AI`) and lack an intuitive interface for non-technical users to test and visualize predictions in real time. The objective is to build an interactive web prototype that processes raw user text, merges sub-word entities cleanly, and highlights detected entities clearly.

## DESIGN STEPS:

### STEP 1: Environment Setup & Model Connection
Configure the Python environment by loading the required libraries (`requests`, `json`, `gradio`, `dotenv`) and connecting to the Hugging Face Inference Endpoint hosting the `dslim/bert-base-NER` model via API authorization.

### STEP 2: Token Post-Processing (`merge_tokens`)
Implement a helper function to iterate through the model's predicted token list and merge consecutive sub-word tokens belonging to the same entity tag (e.g., combining `B-` and `I-` tags and stripping `##` prefixes) while averaging their confidence scores.

### STEP 3: Gradio Interface Construction & Deployment
Wrap the NER prediction and token-merging pipeline inside a `gr.Interface()` component featuring a multi-line `Textbox` for input, a `HighlightedText` component for visual entity tagging, and pre-loaded sample inputs, then launch the web application with a shareable public link.

## PROGRAM:

```python
import os
import json
import requests
import gradio as gr
from dotenv import load_dotenv, find_dotenv

# Load environment variables
_ = load_dotenv(find_dotenv())
hf_api_key = os.environ['HF_API_KEY']
API_URL = os.environ['HF_API_NER_BASE']

# Helper function to query the Hugging Face Inference Endpoint
def get_completion(inputs, parameters=None, ENDPOINT_URL=API_URL):
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }
    data = {"inputs": inputs}
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST", ENDPOINT_URL, headers=headers, data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))

# Helper function to merge sub-word tokens
def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            merged_tokens.append(token)
    return merged_tokens

# Prediction function for Gradio
def ner(input_text):
    output = get_completion(input_text, parameters=None, ENDPOINT_URL=API_URL)
    merged_tokens = merge_tokens(output)
    return {"text": input_text, "entities": merged_tokens}

# Build and launch Gradio interface
gr.close_all()
demo = gr.Interface(
    fn=ner,
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
    outputs=[gr.HighlightedText(label="Text with entities")],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Andrew, I'm building DeepLearningAI and I live in California",
        "My name is Poli, I live in Vienna and work at HuggingFace"
    ]
)

demo.launch(share=True)
```

## OUTPUT:
<img width="1920" height="1080" alt="Screenshot (3299)" src="https://github.com/user-attachments/assets/c9094a13-ec80-4b30-9191-5f766280526e" />


Thus, a Named Entity Recognition (NER) prototype application was successfully designed, implemented, and deployed using a fine-tuned transformer model and the Gradio framework.
