# Library verifier sidecar

CPU-only HTTP service that scores how well a page's text supports a statement,
using `lytang/MiniCheck-RoBERTa-Large`. Library calls it to drop unsupported
facts from research dossiers. If it is down, Library keeps working and says
the model check was unavailable.

Install (user service; model weights come from the shared HF cache):

    uv venv ~/Documents/services/library-verifier/venv
    uv pip install --python ~/Documents/services/library-verifier/venv/bin/python \
        torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python ~/Documents/services/library-verifier/venv/bin/python \
        transformers safetensors sentencepiece
    cp library-verifier.service ~/.config/systemd/user/
    systemctl --user daemon-reload && systemctl --user enable --now library-verifier

`HF_HUB_OFFLINE=1` is set in the unit, so the model must already be in the cache
(`HF_HOME`) -- run once without it, or `huggingface-cli download` first.

API: `POST /verify {"pairs":[{"claim","evidence"}]}` -> `{"scores":[p_supported,...]}`;
`GET /health`. Loopback only; request text is never logged.
Defaults chosen from a two-scenario bake-off (see docs): threshold 0.97.

Model directory: the unit points `LIBRARY_VERIFIER_MODEL` at a local folder
(`~/Documents/services/library-verifier/model`) of symlinks into the HF cache:
config/tokenizer files from the `main` snapshot and `model.safetensors` from the
safetensors-conversion snapshot, because offline mode cannot combine the two.
