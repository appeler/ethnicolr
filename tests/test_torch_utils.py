"""
Tests for shared PyTorch utilities (device selection policy).
"""

import torch

from ethnicolr.torch_utils import CharacterNgramLSTM, select_inference_device


class TestDevicePolicy:
    def test_env_override_cpu(self, monkeypatch):
        monkeypatch.setenv("ETHNICOLR_DEVICE", "cpu")
        assert select_inference_device() == torch.device("cpu")

    def test_env_override_mps(self, monkeypatch):
        monkeypatch.setenv("ETHNICOLR_DEVICE", "mps")
        assert select_inference_device() == torch.device("mps")

    def test_default_never_selects_mps(self, monkeypatch):
        monkeypatch.delenv("ETHNICOLR_DEVICE", raising=False)
        assert select_inference_device().type in ("cpu", "cuda")


class TestCharacterNgramLSTM:
    def test_scores_a_batch_of_one_without_gradients(self):
        # A single unknown surname reaches the LSTM as a batch of one under
        # no_grad; torch 2.16's oneDNN path failed on exactly this shape.
        torch.manual_seed(0)
        model = CharacterNgramLSTM(vocabulary_size=50, category_count=4).eval()
        names = torch.randint(1, 50, (3, 12))
        with torch.no_grad():
            one = model(names[:1])
            batch = model(names)
        assert one.shape == (1, 4)
        torch.testing.assert_close(one, batch[:1])

    def test_scoring_leaves_torch_backend_flags_alone(self):
        # The flag is process-wide; toggling it raced with other threads.
        torch.manual_seed(0)
        model = CharacterNgramLSTM(vocabulary_size=50, category_count=4).eval()
        seen = []
        model.lstm.register_forward_pre_hook(
            lambda *_: seen.append(torch.backends.mkldnn.enabled)
        )
        before = torch.backends.mkldnn.enabled
        with torch.no_grad():
            model(torch.randint(1, 50, (1, 12)))
        assert seen
        assert all(flag == before for flag in seen)
        assert torch.backends.mkldnn.enabled == before
