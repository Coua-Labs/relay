"""Pinned causal LM profiles shared by the desktop and notebook client."""

QWEN = "Qwen/Qwen2.5-0.5B"
SMOLLM = "HuggingFaceTB/SmolLM2-135M"
MODELS = {
    QWEN: {
        "folder": "qwen",
        "architecture": "Qwen2ForCausalLM",
        "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "vocab_size": 151936,
        "files": {
            "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
            "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
        },
    },
    SMOLLM: {
        "folder": "smollm2",
        "architecture": "LlamaForCausalLM",
        "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "vocab_size": 49152,
        "tokenizer_files": {
            "special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
            "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
            "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        },
        "files": {
            "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
            "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
        },
    },
}
