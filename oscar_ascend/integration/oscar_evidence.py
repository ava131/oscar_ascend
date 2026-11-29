"""Print one confirmation after a real OSCAR forward per TP worker process."""
def install_oscar_evidence(module, patch):
    def observe(original):
        reported = False
        def forward(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
            nonlocal reported
            output = original(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)
            if (not reported and attn_metadata is not None and not attn_metadata.is_draft
                    and not attn_metadata.capture_origin and not attn_metadata.dummy_origin
                    and query.shape[0] and attn_metadata.num_actual_tokens > 0):
                import torch
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                print(f"[oscar] attention rank={rank} layer={layer.layer_name} "
                      f"kv_store=int2 tokens={attn_metadata.num_actual_tokens} status=submitted", flush=True)
                reported = True
            return output
        return forward
    patch(module.OscarAttentionImpl, "forward", observe)
