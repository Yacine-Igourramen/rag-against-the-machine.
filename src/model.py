import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel, logging

class LLM_Model:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        self._device = device
        self._dtype = torch.float16 if self._device in ["cuda", "mps"] else torch.float32
        self._tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if self._tokenizer.pad_token_id is None:
            # ensure we have a pad token to keep batch helpers happy
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self._dtype,
            device_map="auto" if self._device == "cuda" else None,
            trust_remote_code=True,
        )
        self._model.to(self._device)
        self._model.eval()

        # switch to inference-only mode
        for p in self._model.parameters():
            p.requires_grad = False

    def encode(self, text: str) -> torch.Tensor:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], device=self._device, dtype=torch.long)


    def decode(self, ids: torch.Tensor | list[int]) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self._tokenizer.decode(ids, skip_special_tokens=True)


    @torch.inference_mode()
    def generate(self, query, context):
        context = "\n\n".join(context)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical assistant. "
                    "Answer the question using the provided context. "
                    "Do not invent information. "
                    "If the context doesn't contain the answer, say so."
                    "answer directely from the retrived sources do not explain your thinking"
                )
            },
            {
                "role": "user",
                "content": f"""
                    Context:
                    {context}

                    Question:
                    {query}
                """
            }
        ]

        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False
        ).to(self._device)

        outputs = self._model.generate(
            **inputs,
            max_new_tokens=500,
            do_sample=False
        )

        generated = outputs[0, inputs["input_ids"].shape[-1]:]
        return self.decode(generated)