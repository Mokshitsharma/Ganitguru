"""Model forward pass, loss masking, KV-cache equivalence and the calc tool in generation."""
import pytest
import torch

from ganitguru.scratch_llm.model import GPT, GPTConfig, make_config


def tiny(**kw):
    return GPT(GPTConfig(vocab_size=300, d_model=64, n_layers=2, n_heads=4, max_seq_len=64, **kw))


def test_forward_shapes_and_loss():
    m = tiny()
    torch.manual_seed(0)
    x, y = torch.randint(0, 300, (2, 16)), torch.randint(0, 300, (2, 16))
    logits, loss = m(x, y)
    assert logits.shape == (2, 16, 300)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert abs(float(loss) - torch.log(torch.tensor(300.0)).item()) < 1.0  # ~uniform at init


def test_loss_mask_ignores_masked_tokens():
    m = tiny()
    x = torch.randint(0, 300, (1, 8))
    y1, y2 = x.clone(), x.clone()
    y2[0, :4] = (y2[0, :4] + 7) % 300  # change only masked targets
    mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    assert torch.allclose(m(x, y1, mask)[1], m(x, y2, mask)[1])


def test_weight_tying_and_param_counts():
    m = tiny()
    assert m.lm_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()
    n_tiny = GPT(make_config("tiny", 8000)).num_params()
    n_base = GPT(make_config("base", 8000)).num_params()
    assert 8e6 <= n_tiny <= 12e6, n_tiny
    assert 40e6 <= n_base <= 60e6, n_base


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = tiny().eval()
    x = torch.randint(0, 300, (1, 12))
    full = m.lm_head(m.norm(_hidden(m, x)))[0, -1]
    caches = [{} for _ in m.blocks]
    m(x[:, :5], kv_caches=caches, pos=0)
    m(x[:, 5:9], kv_caches=caches, pos=5)  # multi-token continuation (calc injection path)
    out = None
    for i in range(9, 12):
        out, _ = m(x[:, i:i + 1], kv_caches=caches, pos=i)
    assert torch.allclose(out[0, -1], full, atol=1e-4)


def _hidden(m, x):
    cos, sin = m.rope_cos[: x.shape[1]], m.rope_sin[: x.shape[1]]
    h = m.tok_emb(x)
    for b in m.blocks:
        h = b(h, cos, sin)
    return h


def test_grad_checkpoint_same_loss():
    torch.manual_seed(0)
    a = tiny()
    b = tiny(grad_checkpoint=True)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 300, (2, 16))
    la, lb = a(x, x)[1], b(x, x)[1]
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb)
    assert torch.allclose(a.tok_emb.weight.grad, b.tok_emb.weight.grad, atol=1e-6)


def test_generate_injects_calc_result(tmp_path):
    """A model forced to emit '<calc>6*7</calc>' must get '42' injected by the tool."""
    from ganitguru.scratch_llm import generate as G
    from pathlib import Path

    tokp = Path("checkpoints/tokenizer.json")
    if not tokp.exists():
        pytest.skip("trained tokenizer not present")
    tok = G.GGTokenizer(tokp)
    script = tok.encode("<calc>6*7</calc>") + [tok.eos_id]

    class Scripted(torch.nn.Module):
        """Emits a fixed token script, ignoring its input (lets us test the tool loop alone)."""
        def __init__(self):
            super().__init__()
            self.blocks = [None]
            self.rope_cos = torch.zeros(1024, 1)
            self.i = 0

        def forward(self, idx, kv_caches=None, pos=0):
            logits = torch.full((1, 1, tok.vocab_size), -1e9)
            logits[0, 0, script[min(self.i, len(script) - 1)]] = 0
            self.i += 1
            return logits, None

    r = G.generate(Scripted(), tok, "<bos><en><q>6 × 7<steps>", max_new=20)
    assert r.calc_calls == [("6*7", "42")]
    assert "</calc>42" in r.text
