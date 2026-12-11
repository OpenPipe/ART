def is_art_adapter_param_name(name: str) -> bool:
    return any(
        segment in name
        for segment in (
            ".lora.",
            ".q_proj_lora.",
            ".k_proj_lora.",
            ".v_proj_lora.",
            ".qkv_lora.",
            ".q_lora.",
            ".k_lora.",
            ".v_lora.",
            ".b_lora.",
            ".f_a_lora.",
            ".f_b_lora.",
            ".g_a_lora.",
            ".g_b_lora.",
            ".q_a_lora.",
            ".q_b_lora.",
            ".kv_a_lora.",
            ".lm_head_lora.",
            ".z_lora.",
            ".gate_lora.",
            ".up_lora.",
            ".wq_du_lora.",
            ".wr_du_lora.",
            ".gate_attn_lora.",
            ".wk_dv_lora.",
            ".wv_dv_lora.",
        )
    )


def canonical_art_param_name(name: str) -> str:
    segments = name.split(".")
    while segments and segments[0] == "module":
        segments = segments[1:]

    canonical: list[str] = []
    i = 0
    while i < len(segments):
        if segments[i] == "_orig_mod":
            i += 1
            continue
        if i + 1 < len(segments):
            current = segments[i]
            nxt = segments[i + 1]
            if (
                current
                in {
                    "linear_proj",
                    "linear_qkv",
                    "in_proj",
                    "linear_fc1",
                    "linear_fc2",
                    "fc1_latent_proj",
                    "fc2_latent_proj",
                }
                and nxt == current
            ):
                canonical.append(current)
                i += 2
                continue
            if current in {"out_proj", "wo_ud", "o_proj"} and nxt == "linear_proj":
                canonical.append(current)
                i += 2
                continue
            if current == "row_parallel_lora" and nxt == "linear_proj":
                i += 2
                continue
        canonical.append(segments[i])
        i += 1
    return ".".join(canonical)
