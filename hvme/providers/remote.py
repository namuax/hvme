"""Provider that calls Hvme-LM through an OpenAI-compatible server (vLLM etc.) for on-premises serving.

The chat template is applied with the local tokenizer and the raw text is sent to /v1/completions. This way the tool loop of hvme.lm.sample.generate_tools
(stop at </tool_call>, append the causal_engine result, continue) runs on the same strings as with an HF model.

    vllm serve namuax/hvme-lm-9b --served-model-name hvme-lm --port 8011
    lm = RemoteProvider("http://127.0.0.1:8011/v1", "hvme-lm", tokenizer="namuax/hvme-lm-9b")
"""
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def load_tokenizer(path: str, **kw):
    """Tokenizer for a local folder or a Hugging Face repo id.

    Qwen4-based releases (namuax/hvme-lm-35b) ship a Jinja-only tokenizer in tokenizer-compat/; the top-level one needs trust_remote_code.
    That subfolder is used when present, otherwise the top level (Qwen3.5-based releases such as namuax/hvme-lm-9b).
    transformers is imported here so that the base install (no [vllm] or [hf] extra) can still import this module and hvme.lm.sample.
    """
    from transformers import AutoTokenizer
    if os.path.isdir(path):
        sub = os.path.join(path, "tokenizer-compat")
        return AutoTokenizer.from_pretrained(sub if os.path.isdir(sub) else path, **kw)
    try:
        from huggingface_hub import file_exists
        if file_exists(path, "tokenizer-compat/tokenizer_config.json"):
            return AutoTokenizer.from_pretrained(path, subfolder="tokenizer-compat", **kw)
    except Exception:  # offline or not a repo id: fall back to the plain load, which gives the usual error if the path is wrong
        pass
    return AutoTokenizer.from_pretrained(path, **kw)


def special_tool_tokens(tok) -> bool:
    """True if the tokenizer registers </tool_call> as a special token (Qwen4); False for Qwen3.5, where it is ordinary text."""
    return any(t.content == "</tool_call>" and t.special for t in tok.added_tokens_decoder.values())


class RemoteProvider:
    supports_logits = False

    def __init__(self, base_url: str, model: str, tokenizer: str, batch_size: int = 16, timeout: int = 600):
        self.base_url, self.model_name, self.batch_size, self.timeout = base_url.rstrip("/"), model, batch_size, timeout
        self.name = f"remote:{model}"
        self.tok = load_tokenizer(tokenizer)
        # Qwen4 marks <tool_call>/</tool_call> as special tokens; skipping special tokens would delete them, so the stop string never matches
        self.skip_special = not special_tool_tokens(self.tok)

    def _post(self, prompt: str, max_new_tokens: int, stop: list[str], sampling: dict) -> str:
        body = {"model": self.model_name, "prompt": prompt, "max_tokens": max_new_tokens, "stop": stop, "include_stop_str_in_output": True,
                "skip_special_tokens": self.skip_special, "spaces_between_special_tokens": False} | sampling
        req = urllib.request.Request(f"{self.base_url}/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["text"]

    def generate_raw(self, texts: list[str], max_new_tokens: int, stop: list[str], do_sample: bool = False, temperature: float = 0.7,
                     top_p: float = 0.95) -> list[str]:
        """Chat-templated strings -> continuations. Requests are sent concurrently so the server can batch them."""
        sampling = {"temperature": temperature, "top_p": top_p} if do_sample else {"temperature": 0.0}
        with ThreadPoolExecutor(self.batch_size) as ex:
            return list(ex.map(lambda t: self._post(t, max_new_tokens, stop, sampling), texts))

    def complete(self, prompts, max_new_tokens=1024):
        ctx = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
        return self.generate_raw(ctx, max_new_tokens, [])
