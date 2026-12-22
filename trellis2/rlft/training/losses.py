import torch


def sample_flow_matching_t_for_training(
    batch_size: int,
    logit_normal_mu: float = 1.0,
    logit_normal_sigma: float = 1.0,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    t = torch.randn(batch_size, device=device, generator=generator)
    return torch.sigmoid(logit_normal_mu + t * logit_normal_sigma)


def sparse_flow_matching_xt_and_target(
    x0,
    t: torch.Tensor,
    eps=None,
    sigma_min: float = 1e-5,
):
    if eps is None:
        eps = x0.replace(torch.randn_like(x0.feats))
    batch_index = x0.coords[:, 0].long()
    t_feats = t.index_select(0, batch_index).view((x0.feats.shape[0],) + (1,) * (x0.feats.ndim - 1))
    xt = x0.replace((1 - t_feats) * x0.feats + (sigma_min + (1 - sigma_min) * t_feats) * eps.feats)
    target = x0.replace((1 - sigma_min) * eps.feats - x0.feats)
    return xt, target, eps


def sparse_topoft_flow_loss(
    model,
    x0,
    t: torch.Tensor,
    cond: torch.Tensor,
    token_advantage: torch.Tensor,
    old_pred=None,
    *,
    eps=None,
    xt=None,
    flow_target=None,
    sigma_min: float = 1e-5,
    loss_mode: str = "dual_branch",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """TopoFT and ablation objectives: sum token losses, then mean over samples.

    Direct weighting keeps the signed advantage on flow MSE. Dual-branch
    negative tokens use the optimizer-update-frozen old velocity as an extrapolation
    anchor, without multiplying their MSE by the advantage again.
    """
    if loss_mode not in {"dual_branch", "direct_weighting"}:
        raise ValueError(f"Unsupported TopoFT loss_mode: {loss_mode}")
    if (xt is None) != (flow_target is None):
        raise ValueError("xt and flow_target must be supplied together")
    if xt is None:
        if eps is None:
            eps = x0.replace(torch.randn_like(x0.feats))
        xt, flow_target, _ = sparse_flow_matching_xt_and_target(
            x0, t, eps=eps, sigma_min=sigma_min
        )
    elif not torch.equal(xt.coords, x0.coords) or not torch.equal(flow_target.coords, x0.coords):
        raise ValueError("precomputed flow tensors do not match TopoFT tokens")
    advantage = token_advantage.to(device=x0.device, dtype=torch.float32).reshape(-1)
    if int(advantage.numel()) != int(x0.feats.shape[0]) or not torch.isfinite(advantage).all():
        raise ValueError("TopoFT requires one finite advantage per active shape-SLat token")
    if loss_mode == "dual_branch":
        if old_pred is None or not torch.equal(old_pred.coords, x0.coords):
            raise ValueError("old velocity coordinates do not match TopoFT tokens")
    prediction = model(xt, t * 1000, cond)
    if not torch.equal(prediction.coords, x0.coords):
        raise ValueError("current velocity coordinates do not match TopoFT tokens")
    target = flow_target.feats.detach().float()
    if loss_mode == "direct_weighting":
        token_mse = (prediction.feats.float() - target).square().flatten(1).mean(dim=1)
        token_loss = advantage * token_mse
    else:
        old = old_pred.feats.detach().float()
        negative_target = old + advantage[:, None] * (target - old)
        positive = advantage >= 0
        chosen_target = torch.where(positive[:, None], target, negative_target)
        token_mse = (prediction.feats.float() - chosen_target).square().flatten(1).mean(dim=1)
        token_loss = torch.where(positive, advantage * token_mse, token_mse)
    batch_size = int(x0.shape[0])
    sample_losses = torch.zeros(batch_size, device=x0.device, dtype=token_loss.dtype)
    sample_losses.index_add_(0, x0.coords[:, 0].long(), token_loss)
    numerator = sample_losses.sum()
    sample_count = torch.tensor(batch_size, device=x0.device, dtype=torch.float32)
    return numerator, sample_count, {
        "positive_token_count": (advantage > 0).sum().detach(),
        "negative_token_count": (advantage < 0).sum().detach(),
        "zero_token_count": (advantage == 0).sum().detach(),
        "loss_numerator": numerator.detach(),
    }


