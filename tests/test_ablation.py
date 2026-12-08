import torch

from vade.ablation import initialize_pair
from vade.model import Autoencoder


def test_pair_changes_only_cluster_means():
    torch.manual_seed(42)
    images = torch.rand(24, 8)
    ae = Autoencoder(8, 3)
    config = {
        "input_dim": 8,
        "latent_dim": 3,
        "n_clusters": 4,
        "seed": 42,
        "device": "cpu",
        "batch_size": 8,
        "gmm_n_init": 1,
    }
    gmm, random, indices = initialize_pair(ae, images, config)
    expected = ae.encode(images[indices]).detach()
    torch.testing.assert_close(random.cluster_means, expected)
    assert len(set(indices)) == 4
    _, _, repeated = initialize_pair(ae, images, config)
    assert indices == repeated
    for key, value in gmm.state_dict().items():
        other = random.state_dict()[key]
        assert (not torch.equal(value, other)) == (key == "cluster_means")
        assert value.data_ptr() != other.data_ptr()
