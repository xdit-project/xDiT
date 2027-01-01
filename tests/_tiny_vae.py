import hashlib


def make_tiny_vae_checkpoint(tiny_vae_module, tmp_path, monkeypatch):
    import torch
    from diffusers import AutoencoderTiny
    from safetensors.torch import save_file

    hf_home = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    hf_files = {}
    monkeypatch.setattr(tiny_vae_module, "hf_hub_download", lambda repo, filename, **kwargs: hf_files[repo, filename])

    def make(codec, variant=None, change=None, *, populate_cache=True):
        variant = tiny_vae_module.resolve_tiny_vae_variant(codec, variant)
        # Generate bulk tensor shapes and use upstream output biases to exercise decode.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            if codec in ("taef1", "taesd3"):
                state = AutoencoderTiny(latent_channels=16).state_dict()
            elif codec in ("taef2", "taeqi2_1"):
                decoder = (
                    tiny_vae_module._ImageDecoder() if codec == "taef2" else tiny_vae_module._Qwen21Decoder(variant)
                )
                encoder = (
                    tiny_vae_module._ImageEncoder() if codec == "taef2" else tiny_vae_module._F16ImageEncoder(variant)
                )
                state = {
                    f"decoder.layers.{int(index) - 1}.{suffix}": tensor
                    for key, tensor in decoder.state_dict().items()
                    for index, suffix in [key.split(".", 1)]
                }
                state.update({f"encoder.layers.{key}": tensor for key, tensor in encoder.state_dict().items()})
                if codec == "taef2":
                    state["decoder.layers.18.bias"] = torch.tensor([-2.0, 0.75, 2.0])
                else:
                    state["decoder.layers.18.weight"].zero_()
                    state["decoder.layers.18.bias"] = torch.tensor([-2.0, 0.75, 2.0, 0.25]).repeat_interleave(4)
            else:
                channels, patch_size = (24, 2) if codec == "taeh3" else tiny_vae_module._VIDEO_CODECS[codec][1:3]
                state = {
                    f"decoder.{key}": tensor
                    for key, tensor in tiny_vae_module._VideoDecoder(channels, patch_size, variant == "super")
                    .state_dict()
                    .items()
                }
                encoder = tiny_vae_module._VideoEncoder(channels, patch_size, is_h3=codec == "taeh3")
                state.update({f"encoder.{key}": tensor for key, tensor in encoder.state_dict().items()})
                state["decoder.22.bias"] = torch.tensor([-2.0, 0.75, 2.0]).repeat_interleave(patch_size**2)
                if codec == "taeh3":
                    state["decoder.22.weight"].zero_()
        if change is not None:
            change(state)
        filename, _ = tiny_vae_module._CHECKPOINTS[codec][variant]
        if codec in tiny_vae_module._HF_REVISIONS:
            path = tmp_path / codec / filename
            hf_files[f"madebyollin/{codec}", filename] = path
        elif populate_cache:
            path = hf_home / "tiny_vae" / filename
        else:
            path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(state, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setitem(tiny_vae_module._CHECKPOINTS[codec], variant, (filename, digest))
        return path

    return make
