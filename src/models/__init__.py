"""Local (HF/vLLM) generation providers for src.generate's `kind='local'` branch.

Kept out of src/llm/ because src/llm/ is for API clients; local models load
weights into GPU memory and have very different lifecycle (per-process, not
per-call).
"""
