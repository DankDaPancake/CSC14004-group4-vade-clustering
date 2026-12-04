import torch

from vade.model import VaDE
from vade.training import load_vade_checkpoint, save_checkpoint


def test_vade_batch_and_gradient():
    model = VaDE(input_dim=8, latent_dim=3, n_clusters=7)
    x = torch.rand(4, 8)
    recon, mean, logvar, gamma = model(x)
    assert recon.shape == x.shape
    assert ((recon >= 0) & (recon <= 1)).all()
    assert mean.shape == logvar.shape == (4, 3)
    assert gamma.shape == (4, 7)
    assert (gamma >= 0).all()
    torch.testing.assert_close(gamma.sum(1), torch.ones(4))
    losses = model.loss(x)
    assert all(value.isfinite() for value in losses.values())
    losses["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.cluster_means.grad.abs().sum() > 0


def test_checkpoint_preserves_predictions(tmp_path):
    model = VaDE(input_dim=8, latent_dim=3, n_clusters=7)
    x = torch.rand(4, 8)
    path = tmp_path / "model.pt"
    config = {"input_dim": 8, "latent_dim": 3, "n_clusters": 7}
    save_checkpoint(path, model, config, -10.0, "test")
    loaded = load_vade_checkpoint(path)
    torch.testing.assert_close(loaded.cluster_proba(x), model.cluster_proba(x))
    assert torch.equal(loaded.predict(x), model.predict(x))


def test_elbo_matches_distribution_terms():
    model = VaDE(input_dim=8, latent_dim=3, n_clusters=2).double()
    x = torch.rand(4, 8, dtype=torch.float64)
    mean = model.encode(x)
    posterior = torch.distributions.Normal(mean, torch.ones_like(mean))
    generator = torch.Generator().manual_seed(12)
    z = mean + torch.randn(mean.shape, dtype=mean.dtype, generator=generator)
    components = torch.distributions.Normal(model.cluster_means, torch.ones_like(model.cluster_means))
    prior = torch.distributions.Categorical(logits=model.cluster_logits)
    gamma = torch.distributions.Categorical(
        logits=components.log_prob(z[:, None]).sum(-1) + prior.logits
    )
    gaussian_kl = torch.distributions.kl_divergence(
        torch.distributions.Normal(posterior.loc[:, None], posterior.scale[:, None]), components
    ).sum(-1)
    recon = torch.nn.functional.binary_cross_entropy_with_logits(
        model.decoder(z), x, reduction="none"
    ).sum(-1)
    expected = recon + (gamma.probs * gaussian_kl).sum(-1)
    expected = expected + torch.distributions.kl_divergence(gamma, prior)
    actual = model.loss(x, torch.Generator().manual_seed(12))["loss"]
    torch.testing.assert_close(actual, expected.mean())
