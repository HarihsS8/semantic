# Semantic Understanding

A Python semantic understanding engine that uses Sentence Transformers for similarity,
document search, and memory retrieval, with a dependency-free TF-IDF fallback:

- semantic text similarity
- keyword extraction
- named-value entity extraction
- intent classification
- local document search and question answering

## Install

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The default model is `all-MiniLM-L6-v2`. It is downloaded automatically on first use.

## Usage

Analyze text:

```bash
python semantic.py analyze "Hello, how can I fix my broken laptop?"
```

Compare two texts:

```bash
python semantic.py similarity "refund for a damaged laptop" "customer returned a broken computer"
```

Answer questions from a text document:

```bash
python semantic.py answer "How long does shipping take?" --document document.txt
```

The document is split on blank lines, and the most relevant paragraph is returned.

## Python API

```python
from semantic import SemanticEngine

engine = SemanticEngine([
    "Returns are processed within five business days.",
    "Shipping takes two business days.",
])

print(engine.analyze("I need help with a broken order"))
print(engine.search("When will I receive my refund?"))
print(engine.answer("How long does shipping take?"))

# Store and retrieve associated memories
engine.remember("A broken laptop was reported last Tuesday")
engine.remember("The package was delivered on Friday")
print(engine.find_similar_memories("My laptop was damaged"))
```

## Test

```bash
python -m unittest -v
```

## License

This project is licensed under the [MIT License](LICENSE).
