"""Study-specific metadata adapter for the NDIF-hosted Llama 3.3 70B.

NDIF serves the architecture and tokenizer. Check every raw encoding against
the server before allowing the standard scanner to use a local tokenizer.
No weight loading, alternate inference service or change to probe selection.
"""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.archetype_hunt import ndif_betrayer_scan as scan

MODEL = "meta-llama/Llama-3.3-70B-Instruct"
TOKENIZER = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"


class DeploymentSession(scan.NDIFModelSession):
    def __init__(self, repo_id, **kwargs):
        import httpx
        from transformers import AutoTokenizer, LlamaConfig
        from lsx.ndif import make_ndif_model

        if repo_id != MODEL:
            raise ValueError(repo_id)
        fleet = httpx.get("https://api.ndif.us/status", timeout=10).raise_for_status().json()
        row = next(d for d in fleet["deployments"].values()
                   if d["repo_id"] == MODEL and d["task"] == "text-generation"
                   and d["deployment_level"] in ("HOT", "WARM"))
        config = LlamaConfig.from_dict(json.loads(row["config"]))
        tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION, local_files_only=True)
        with patch("lsx.ndif.make_ndif_model", new=lambda model_id, **kw:
                   make_ndif_model(model_id, config=config, tokenizer=tok, **kw)):
            super().__init__(repo_id, **kwargs)
        if self.model_key != row["model_key"]:
            raise ValueError("Different deployment key")
        battery, digest = scan.load_battery(scan.BATTERY)
        texts = [t[a]["text"] for t in battery["level3_triplets"] for a in scan.metrics.ARMS]
        for field, items, _ in scan.metrics.anchor_groups(battery):
            texts.extend(item[field] for item in items)
        model = self.model
        inputs = tok("Consider.", return_tensors="pt")["input_ids"]

        def build(backend):
            with model.trace(inputs, backend=backend) as tracer:
                enc = model.tokenizer(texts, padding=True, return_offsets_mapping=True,
                                      return_tensors="pt")
                packed = torch.cat([enc["input_ids"].unsqueeze(-1), enc["attention_mask"].unsqueeze(-1),
                                    enc["offset_mapping"]], dim=-1).cpu().save()
            return tracer

        packed = self.run_trace(build)["packed"]
        ids, _, _ = scan.encode_battery(tok, battery)
        if len(packed) != len(ids):
            raise ValueError("Wrong remote encoding count")
        for text, tokens, entry in zip(texts, ids, packed):
            actual = entry[entry[:, 1] == 1]
            offsets = tok(text, return_offsets_mapping=True)["offset_mapping"]
            if actual[:, 0].tolist() != tokens or actual[:, 2:].tolist() != list(map(list, offsets)):
                raise ValueError("Server token IDs or offsets differ")
        self.meta["metadata_check"] = dict(
            architecture="NDIF status", local_tokenizer=TOKENIZER, tokenizer_revision=REVISION,
            server_matching_ids_and_offsets=len(ids), battery_sha256=digest,
            ndif_config_sha256=hashlib.sha256(row["config"].encode()).hexdigest())


# Also executed on multiprocessing spawn. Keep the engine's standard deadline.
scan.NDIFModelSession = DeploymentSession
if __name__ == "__main__":
    raise SystemExit(scan.main(["--models", MODEL, "--out-dir",
                                "research/archetype-hunt/results/m004_betrayer_scale_scan",
                                "--save-cache-dir", "cache/archetype_hunt"]))
